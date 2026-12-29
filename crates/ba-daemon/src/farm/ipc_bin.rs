//! Zero-JSON `BFI1` packed little-endian binary IPC between a local session
//! daemon and the local farm broker for `RemoteRun`, `StartRemote` (pinned
//! in-DC CAS render), and explicit `PullScene` (`--pull-scene`).

use super::ipc::{HEARTBEAT, IDLE_TIMEOUT, REQUEST_LIMIT, broker_failed, broker_wait, connect, failed, publication_failed};
use crate::actor::CloudPermit;
use anyhow::{Context, Result, bail, ensure};
use ba_commands::handlers::jobs;
use ba_farm::{
    Hash, Id, Unit,
    broker::{Event, Home, PullSceneEvent, RemoteRunEvent},
};
use ba_protocol::{
    CommandError, ErrorCode,
    farm::{
        Device, Outcome, Product, RenderLane, RunSpec,
        cloud_broker::{decode_run_spec_le, encode_run_spec_le},
        remote_run::{
            IPC_MAGIC, IPC_TAG_CLIENT_ALIVE, IPC_TAG_COMPLETE, IPC_TAG_HEARTBEAT,
            IPC_TAG_PUBLISHED, IPC_TAG_PULL_DONE, IPC_TAG_PULL_SCENE, IPC_TAG_REFUSED,
            IPC_TAG_REMOTE_RUN, IPC_TAG_REMOTE_RUN_DONE, IPC_TAG_RENDERED, IPC_TAG_SCENE_CHUNK,
            IPC_TAG_START_REMOTE, IPC_TAG_UPLOAD_READY, IPC_TAG_VERIFIED_FRAME, Reader,
            RemoteRunResult, RemoteRunSpec, RemoteScenePin, Writer, decode_device,
            decode_ipc_header_tail, encode_device, read_ipc_frame, write_ipc_frame,
        },
    },
    transport::{self, Stream},
};
use ba_supervisor::farm;
use serde::de::DeserializeOwned;
use std::{
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Write},
    net::Shutdown,
    path::Path,
    sync::{Arc, mpsc},
    thread,
    time::Duration,
};
use tokio::runtime::Handle;

const STREAM_CHUNK: usize = 256 * 1024;

pub(super) enum FirstFrame<T> {
    Legacy(T),
    Binary { tag: u8, body: Vec<u8> },
}

/// Read the first frame on a local broker IPC socket, distinguishing a `BFI1`
/// binary frame from a legacy big-endian length-prefixed JSON `Open` frame.
pub(super) fn read_first_frame<T: DeserializeOwned>(s: &mut Stream) -> Result<FirstFrame<T>> {
    let mut prefix = [0u8; 4];
    s.read_exact(&mut prefix).context("broker closed")?;
    if prefix == IPC_MAGIC {
        let mut tail = [0u8; 6];
        s.read_exact(&mut tail)?;
        let (tag, len) = decode_ipc_header_tail(&tail).map_err(anyhow::Error::msg)?;
        let mut body = vec![0u8; len as usize];
        if !body.is_empty() {
            s.read_exact(&mut body)?;
        }
        return Ok(FirstFrame::Binary { tag, body });
    }
    let declared = u32::from_be_bytes(prefix) as usize;
    ensure!(declared > 0, "invalid frame length 0");
    ensure!(
        declared <= REQUEST_LIMIT,
        "invalid frame length {declared}: exceeds the {REQUEST_LIMIT} byte limit"
    );
    let mut payload = vec![0u8; declared];
    s.read_exact(&mut payload)?;
    let val = serde_json::from_slice(&payload).context("decode legacy IPC Open frame")?;
    Ok(FirstFrame::Legacy(val))
}

fn write_refused(s: &mut Stream, reason: &str, message: &str, hint: &str) -> Result<()> {
    let mut w = Writer::new();
    w.str(reason).map_err(anyhow::Error::msg)?;
    w.str(message).map_err(anyhow::Error::msg)?;
    w.str(hint).map_err(anyhow::Error::msg)?;
    write_ipc_frame(s, IPC_TAG_REFUSED, &w.0)?;
    Ok(())
}

fn decode_refused(body: &[u8]) -> CommandError {
    let mut r = Reader::new(body);
    let reason = r.str().unwrap_or_else(|_| "refused".to_owned());
    let message = r.str().unwrap_or_else(|_| "farm broker refused request".to_owned());
    let hint = r.str().unwrap_or_default();
    let msg = if message.is_empty() {
        format!("farm broker refused ({reason})")
    } else {
        message
    };
    let mut err = CommandError::new(ErrorCode::InvalidState, msg);
    if !hint.is_empty() {
        err = err.with_hint(hint);
    }
    err
}

fn write_heartbeat(s: &mut Stream, a: u64, b: u64, c: u32) -> io::Result<()> {
    let mut w = Writer::new();
    w.u64(a);
    w.u64(b);
    w.u32(c);
    write_ipc_frame(s, IPC_TAG_HEARTBEAT, &w.0)
}

fn read_frame_with_liveness(s: &mut Stream, idle_timeout: Duration) -> Result<(u8, Vec<u8>)> {
    s.set_read_timeout(Some(idle_timeout))?;
    loop {
        let (tag, body) = read_ipc_frame(s)?;
        if tag == IPC_TAG_HEARTBEAT {
            continue;
        }
        return Ok((tag, body));
    }
}

fn write_opt_id(w: &mut Writer, id: Option<Id>) {
    match id {
        Some(v) => {
            w.bool(true);
            w.raw(&v);
        }
        None => w.bool(false),
    }
}

fn read_opt_id(r: &mut Reader<'_>) -> Result<Option<Id>> {
    if r.bool().map_err(anyhow::Error::msg)? {
        Ok(Some(r.array::<16>().map_err(anyhow::Error::msg)?))
    } else {
        Ok(None)
    }
}

fn write_opt_device(w: &mut Writer, d: Option<Device>) {
    match d {
        Some(dev) => {
            w.bool(true);
            w.u8(encode_device(dev));
        }
        None => w.bool(false),
    }
}

fn read_opt_device(r: &mut Reader<'_>) -> Result<Option<Device>> {
    if r.bool().map_err(anyhow::Error::msg)? {
        Ok(Some(
            decode_device(r.u8().map_err(anyhow::Error::msg)?).map_err(anyhow::Error::msg)?,
        ))
    } else {
        Ok(None)
    }
}

fn parse_permit(raw: &str) -> Result<Option<CloudPermit>> {
    if raw.is_empty() {
        return Ok(None);
    }
    CloudPermit::try_from(raw.to_owned())
        .map(Some)
        .map_err(|_| anyhow::anyhow!("invalid cloud permit"))
}

pub(super) struct DecodedRemoteRunReq {
    pub scope: Hash,
    pub session: String,
    pub generation: Option<Id>,
    pub permit: Option<CloudPermit>,
    pub worker: Option<String>,
    pub spec: RemoteRunSpec,
    pub bundle_len: u64,
}

pub(super) fn decode_remote_run_req(body: &[u8]) -> Result<DecodedRemoteRunReq> {
    let mut r = Reader::new(body);
    let scope = r.array::<32>().map_err(anyhow::Error::msg)?;
    let session = r.str().map_err(anyhow::Error::msg)?;
    let generation = read_opt_id(&mut r)?;
    let permit_raw = r.str().map_err(anyhow::Error::msg)?;
    let permit = parse_permit(&permit_raw)?;
    let worker = r.opt_str().map_err(anyhow::Error::msg)?;
    let spec_bytes = r.bytes().map_err(anyhow::Error::msg)?;
    let spec = RemoteRunSpec::decode_le(&spec_bytes).map_err(anyhow::Error::msg)?;
    let bundle_len = r.u64().map_err(anyhow::Error::msg)?;
    r.finish().map_err(anyhow::Error::msg)?;
    Ok(DecodedRemoteRunReq {
        scope,
        session,
        generation,
        permit,
        worker,
        spec,
        bundle_len,
    })
}

pub(super) struct DecodedStartRemoteReq {
    pub scope: Hash,
    pub generation: Option<Id>,
    pub permit: Option<CloudPermit>,
    pub waiter: Option<Id>,
    pub scene_label: Option<String>,
    pub spec: RunSpec,
    pub pin: RemoteScenePin,
}

pub(super) fn decode_start_remote_req(body: &[u8]) -> Result<DecodedStartRemoteReq> {
    let mut r = Reader::new(body);
    let scope = r.array::<32>().map_err(anyhow::Error::msg)?;
    let generation = read_opt_id(&mut r)?;
    let permit_raw = r.str().map_err(anyhow::Error::msg)?;
    let permit = parse_permit(&permit_raw)?;
    let waiter = read_opt_id(&mut r)?;
    let scene_label = r.opt_str().map_err(anyhow::Error::msg)?;
    let spec_bytes = r.bytes().map_err(anyhow::Error::msg)?;
    let spec = decode_run_spec_le(&spec_bytes).map_err(anyhow::Error::msg)?;
    let pin_bytes = r.bytes().map_err(anyhow::Error::msg)?;
    let pin = RemoteScenePin::decode_le(&pin_bytes).map_err(anyhow::Error::msg)?;
    r.finish().map_err(anyhow::Error::msg)?;
    Ok(DecodedStartRemoteReq {
        scope,
        generation,
        permit,
        waiter,
        scene_label,
        spec,
        pin,
    })
}

pub(super) struct DecodedPullSceneReq {
    pub scope: Hash,
    pub session: String,
    pub generation: Option<Id>,
    pub permit: Option<CloudPermit>,
    pub pin: RemoteScenePin,
}

pub(super) fn decode_pull_scene_req(body: &[u8]) -> Result<DecodedPullSceneReq> {
    let mut r = Reader::new(body);
    let scope = r.array::<32>().map_err(anyhow::Error::msg)?;
    let session = r.str().map_err(anyhow::Error::msg)?;
    let generation = read_opt_id(&mut r)?;
    let permit_raw = r.str().map_err(anyhow::Error::msg)?;
    let permit = parse_permit(&permit_raw)?;
    let pin_bytes = r.bytes().map_err(anyhow::Error::msg)?;
    let pin = RemoteScenePin::decode_le(&pin_bytes).map_err(anyhow::Error::msg)?;
    r.finish().map_err(anyhow::Error::msg)?;
    Ok(DecodedPullSceneReq {
        scope,
        session,
        generation,
        permit,
        pin,
    })
}

/// Serve a `BFI1` binary IPC request on the Home farm broker.
pub(super) fn handle_home_bfi1(
    mut s: Stream,
    tag: u8,
    body: &[u8],
    root: &Path,
    home: &Home,
    rt: &Handle,
) -> Result<()> {
    let names = super::names(root)?;
    match tag {
        IPC_TAG_REMOTE_RUN => {
            let req = decode_remote_run_req(body)?;
            ensure!(req.scope == names.scope(), "foreign broker");
            ensure!(
                names.lookup(&req.session)? == req.generation,
                "stale generation"
            );
            s.set_read_timeout(Some(IDLE_TIMEOUT))?;
            s.set_write_timeout(Some(IDLE_TIMEOUT))?;
            let stage_dir = root.join("remote-run-stage");
            fs::create_dir_all(&stage_dir)?;
            let mut staged = tempfile::NamedTempFile::new_in(&stage_dir)?;
            write_ipc_frame(&mut s, IPC_TAG_UPLOAD_READY, &[])?;
            {
                let mut limited = (&mut s).take(req.bundle_len);
                let copied = io::copy(&mut limited, staged.as_file_mut())?;
                ensure!(
                    copied == req.bundle_len,
                    "truncated remote-run bundle upload: expected {}, got {copied}",
                    req.bundle_len
                );
                staged.as_file_mut().flush()?;
            }
            let started = if let Some(permit) = &req.permit {
                home.start_cloud_remote_run(
                    &req.session,
                    req.generation,
                    permit.id(),
                    &req.spec,
                    staged.path(),
                )
            } else {
                let Some(generation) = req.generation else {
                    return write_refused(
                        &mut s,
                        "session_not_granted",
                        "No worker grant for this session; run `ba --session NAME worker host <worker-id>` or pass --provider.",
                        "Check `ba status` and session grants.",
                    );
                };
                // Resolve selector (hostname/label/prefix/alias) if provided.
                let resolved_id = if let Some(sel) = req.worker.as_deref() {
                    let roster = home.roster_for(generation, None);
                    match roster.resolve(sel) {
                        Ok(Some(w)) => Some(w.id.clone()),
                        Ok(None) => {
                            return write_refused(
                                &mut s,
                                "invalid_worker",
                                "Cannot target 'home'/'local' for remote execution.",
                                "Omit --worker to run locally, or pass a remote worker ID.",
                            );
                        }
                        Err(e) => {
                            return write_refused(
                                &mut s,
                                "worker_unavailable",
                                &e.message,
                                e.fix_hint.as_deref().unwrap_or_default(),
                            );
                        }
                    }
                } else {
                    None
                };
                home.start_lan_remote_run(
                    &req.session,
                    generation,
                    resolved_id.as_deref(),
                    &req.spec,
                    staged.path(),
                )
            };
            let mut handle = match started {
                Ok(h) => h,
                Err(e) => {
                    return write_refused(
                        &mut s,
                        "remote_run_refused",
                        &format!("{e:#}"),
                        "Check `ba status` and verify a compatible worker with the Blood toolchain is online and idle.",
                    );
                }
            };
            // Cancel if the session daemon disconnects mid-run.
            let input = Arc::new(s.try_clone()?);
            let reader = input.clone();
            let (disc_tx, disc_rx) = mpsc::sync_channel::<()>(1);
            let pump = thread::spawn(move || {
                let mut r = &*reader;
                let _ = r.set_read_timeout(None);
                let mut buf = [0u8; 16];
                loop {
                    match r.read(&mut buf) {
                        Ok(0) | Err(_) => {
                            let _ = disc_tx.try_send(());
                            break;
                        }
                        Ok(_) => {}
                    }
                }
            });
            let mut last_uploaded = 0u64;
            let mut last_stage = 0u32;
            let res = loop {
                if disc_rx.try_recv().is_ok() {
                    handle.cancel();
                    break Ok(());
                }
                let next = rt.block_on(async {
                    tokio::time::timeout(HEARTBEAT, handle.next()).await
                });
                match next {
                    Err(_) => {
                        write_heartbeat(&mut s, last_uploaded, 0, last_stage)?;
                    }
                    Ok(Some(RemoteRunEvent::Progress {
                        stage,
                        uploaded_bytes,
                        elapsed_ms,
                    })) => {
                        last_uploaded = uploaded_bytes;
                        last_stage = u32::from(stage);
                        write_heartbeat(&mut s, uploaded_bytes, elapsed_ms, last_stage)?;
                    }
                    Ok(Some(RemoteRunEvent::Done(result))) => {
                        let encoded = result.encode_le().map_err(anyhow::Error::msg)?;
                        let mut w = Writer::new();
                        w.u64(encoded.len() as u64);
                        write_ipc_frame(&mut s, IPC_TAG_REMOTE_RUN_DONE, &w.0)?;
                        s.write_all(&encoded)?;
                        s.flush()?;
                        break Ok(());
                    }
                    Ok(Some(RemoteRunEvent::Failed(msg))) => {
                        break write_refused(&mut s, "remote_run_failed", &msg, "");
                    }
                    Ok(None) => {
                        break write_refused(
                            &mut s,
                            "remote_run_failed",
                            "Remote run ended without a result (worker disconnected or cancelled).",
                            "Check `ba status` and retry.",
                        );
                    }
                }
            };
            drop(handle);
            drop(staged);
            transport::interrupt(&input, Shutdown::Both);
            let _ = pump.join();
            res
        }
        IPC_TAG_START_REMOTE => {
            let req = decode_start_remote_req(body)?;
            ensure!(req.scope == names.scope(), "foreign broker");
            ensure!(
                names.lookup(&req.spec.session)? == req.generation,
                "stale generation"
            );
            let publication = req.spec.recipe.product == Product::Sequence;
            let total = req.spec.frames.len() as u32;
            let started = if let Some(permit) = &req.permit {
                home.start_cloud_remote(req.spec, req.generation, permit.id(), &req.pin)
            } else {
                let Some(generation) = req.generation else {
                    return write_refused(
                        &mut s,
                        "session_not_granted",
                        "No worker grant for this session.",
                        "Check `ba status` and session grants.",
                    );
                };
                home.start_remote(req.spec, generation, &req.pin, req.waiter)
            };
            let mut run = match started {
                Ok(r) => r,
                Err(e) => {
                    return write_refused(
                        &mut s,
                        "remote_render_refused",
                        &format!("{e:#}"),
                        "Ensure the producer pod is online (or attach --cloud-volume) and retry.",
                    );
                }
            };
            if publication {
                run.require_publication()?;
            }
            if let Some(label) = req.scene_label {
                run.set_scene_label(&label);
            }
            s.set_read_timeout(None)?;
            s.set_write_timeout(Some(IDLE_TIMEOUT))?;
            let input = Arc::new(s.try_clone()?);
            let reader = input.clone();
            let (id, owner) = (run.id(), home.clone());
            let pump = thread::spawn(move || {
                let mut r = &*reader;
                let mut acknowledged = false;
                while let Ok((ctag, cbody)) = read_ipc_frame(&mut r) {
                    match ctag {
                        IPC_TAG_CLIENT_ALIVE => {}
                        IPC_TAG_PUBLISHED => {
                            let ok = cbody.first().copied() == Some(1);
                            acknowledged = true;
                            owner.finish_publication(id, ok);
                            break;
                        }
                        _ => break,
                    }
                }
                if !acknowledged {
                    owner.cancel(id);
                }
            });
            let res = (|| -> Result<()> {
                loop {
                    let next = rt.block_on(async {
                        tokio::time::timeout(HEARTBEAT, run.next()).await
                    });
                    match next {
                        Err(_) => {
                            let (up, peer, done) = run.progress();
                            write_heartbeat(&mut s, up, peer, done)?;
                        }
                        Ok(Ok(Event::Render { .. })) => {
                            return write_refused(
                                &mut s,
                                "remote_only",
                                "Refusing local Home render for a remote-seeded scene.",
                                "",
                            );
                        }
                        Ok(Ok(Event::Verified {
                            unit,
                            png,
                            elapsed_ms,
                            done,
                        })) => {
                            let mut w = Writer::new();
                            w.u32(unit.ordinal);
                            w.i32(unit.frame);
                            w.u32(unit.recipe_index);
                            w.u64(png.len() as u64);
                            w.u64(elapsed_ms);
                            w.u32(done);
                            write_ipc_frame(&mut s, IPC_TAG_VERIFIED_FRAME, &w.0)?;
                            s.write_all(&png)?;
                            s.flush()?;
                            if publication && done == total {
                                let mut rw = Writer::new();
                                write_opt_device(&mut rw, run.mixed());
                                write_ipc_frame(&mut s, IPC_TAG_RENDERED, &rw.0)?;
                            }
                        }
                        Ok(Ok(Event::Complete)) => {
                            let mut cw = Writer::new();
                            write_opt_device(&mut cw, run.mixed());
                            write_ipc_frame(&mut s, IPC_TAG_COMPLETE, &cw.0)?;
                            return Ok(());
                        }
                        Ok(Err(e)) => {
                            let detail = run
                                .refusal()
                                .and_then(|v| {
                                    v.get("detail")
                                        .and_then(|d| d.as_str())
                                        .map(str::to_owned)
                                })
                                .unwrap_or_else(|| format!("{e:#}"));
                            return write_refused(&mut s, "render_failed", &detail, "");
                        }
                    }
                }
            })();
            drop(run);
            transport::interrupt(&input, Shutdown::Both);
            let _ = pump.join();
            res
        }
        IPC_TAG_PULL_SCENE => {
            let req = decode_pull_scene_req(body)?;
            ensure!(req.scope == names.scope(), "foreign broker");
            ensure!(
                names.lookup(&req.session)? == req.generation,
                "stale generation"
            );
            s.set_read_timeout(Some(IDLE_TIMEOUT))?;
            s.set_write_timeout(Some(IDLE_TIMEOUT))?;
            let stage_dir = root.join("remote-pull-stage");
            fs::create_dir_all(&stage_dir)?;
            let tmp = tempfile::NamedTempFile::new_in(&stage_dir)?;
            let tmp_path = tmp.into_temp_path();
            let started = if let Some(permit) = &req.permit {
                home.start_cloud_pull_scene(
                    &req.session,
                    req.generation,
                    permit.id(),
                    &req.pin,
                    tmp_path.to_path_buf(),
                )
            } else {
                let Some(generation) = req.generation else {
                    return write_refused(
                        &mut s,
                        "session_not_granted",
                        "No worker grant for this session.",
                        "",
                    );
                };
                home.start_lan_pull_scene(
                    &req.session,
                    generation,
                    &req.pin,
                    tmp_path.to_path_buf(),
                )
            };
            let mut handle = match started {
                Ok(h) => h,
                Err(e) => {
                    return write_refused(&mut s, "pull_scene_refused", &format!("{e:#}"), "");
                }
            };
            let mut last_recv = 0u64;
            let mut last_total = req.pin.meta.raw_scene_len;
            let (bytes, sha) = loop {
                let next = rt.block_on(async {
                    tokio::time::timeout(HEARTBEAT, handle.next()).await
                });
                match next {
                    Err(_) => write_heartbeat(&mut s, last_recv, last_total, 0)?,
                    Ok(Some(PullSceneEvent::Progress {
                        received_bytes,
                        total_bytes,
                        ..
                    })) => {
                        last_recv = received_bytes;
                        last_total = total_bytes;
                        write_heartbeat(&mut s, received_bytes, total_bytes, 0)?;
                    }
                    Ok(Some(PullSceneEvent::Done { bytes, sha256 })) => break (bytes, sha256),
                    Ok(Some(PullSceneEvent::Failed(msg))) => {
                        return write_refused(&mut s, "pull_scene_failed", &msg, "");
                    }
                    Ok(None) => {
                        return write_refused(
                            &mut s,
                            "pull_scene_failed",
                            "Remote scene pull ended without completing.",
                            "",
                        );
                    }
                }
            };
            stream_file_as_chunks(&mut s, &tmp_path, bytes, &sha)?;
            Ok(())
        }
        other => bail!("unknown BFI1 request tag {other}"),
    }
}

pub(super) fn stream_file_as_chunks(
    s: &mut Stream,
    path: &Path,
    bytes: u64,
    sha256: &[u8; 32],
) -> Result<()> {
    let mut f = BufReader::with_capacity(STREAM_CHUNK, File::open(path)?);
    let mut buf = vec![0u8; STREAM_CHUNK];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        let mut w = Writer::new();
        w.u32(n as u32);
        write_ipc_frame(s, IPC_TAG_SCENE_CHUNK, &w.0)?;
        s.write_all(&buf[..n])?;
    }
    let mut dw = Writer::new();
    dw.u64(bytes);
    dw.raw(sha256);
    write_ipc_frame(s, IPC_TAG_PULL_DONE, &dw.0)?;
    Ok(())
}

fn open_client_socket(
    root: &Path,
    session: &str,
    permit: Option<&CloudPermit>,
) -> Result<(Stream, Hash, Option<Id>), CommandError> {
    let names = super::names(root).map_err(|e| {
        CommandError::new(ErrorCode::InvalidState, format!("farm scope error: {e}"))
    })?;
    let generation = names.lookup(session).map_err(|e| {
        CommandError::new(ErrorCode::InvalidState, format!("session lookup error: {e}"))
    })?;
    if generation.is_none() && permit.is_none() {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "Cannot execute remotely for session '{session}': no cloud permit and no paired worker grant."
            ),
        )
        .with_hint("Pass --provider NAME --cloud-only, or grant a LAN worker with `ba --session NAME worker host <worker-id>`."));
    }
    let is_forward = permit.is_some_and(CloudPermit::is_forward);
    let socket_path = if is_forward {
        farm::cloud_forward_path(root)
    } else {
        farm::session_path(root)
    };
    let socket = connect(&socket_path).map_err(|e| {
        CommandError::new(
            ErrorCode::InvalidState,
            if is_forward {
                format!("Paired worker cloud-forward broker is unavailable: {e}")
            } else {
                format!("Home farm broker is unavailable (refusing local fallback): {e}")
            },
        )
        .with_hint("Start the farm broker (check `ba status`) and retry.")
    })?;
    Ok((socket, names.scope(), generation))
}

pub(super) fn client_remote_run(
    root: &Path,
    session: &str,
    permit: Option<CloudPermit>,
    worker: Option<&str>,
    spec: &RemoteRunSpec,
    bundle_path: &Path,
) -> Result<RemoteRunResult, CommandError> {
    let (mut s, scope, generation) = open_client_socket(root, session, permit.as_ref())?;
    let bundle_len = fs::metadata(bundle_path)
        .map_err(|e| CommandError::new(ErrorCode::InternalError, format!("stat input bundle: {e}")))?
        .len();
    let spec_bytes = spec
        .encode_le()
        .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;
    let permit_str = permit.map(String::from).unwrap_or_default();
    let mut w = Writer::new();
    w.raw(&scope);
    w.str(session)
        .and_then(|()| {
            write_opt_id(&mut w, generation);
            w.str(&permit_str)
        })
        .and_then(|()| w.opt_str(worker))
        .and_then(|()| w.bytes(&spec_bytes))
        .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;
    w.u64(bundle_len);

    s.set_read_timeout(Some(IDLE_TIMEOUT)).map_err(broker_failed)?;
    s.set_write_timeout(Some(IDLE_TIMEOUT)).map_err(broker_failed)?;
    write_ipc_frame(&mut s, IPC_TAG_REMOTE_RUN, &w.0).map_err(broker_failed)?;

    let (tag, body) =
        broker_wait(|| read_frame_with_liveness(&mut s, IDLE_TIMEOUT)).map_err(broker_failed)?;
    match tag {
        IPC_TAG_UPLOAD_READY => {}
        IPC_TAG_REFUSED => return Err(decode_refused(&body)),
        other => return Err(failed(format!("unexpected BFI1 reply tag {other}"))),
    }

    {
        let mut f = BufReader::with_capacity(
            STREAM_CHUNK,
            File::open(bundle_path).map_err(|e| {
                CommandError::new(ErrorCode::InternalError, format!("open input bundle: {e}"))
            })?,
        );
        let copied = broker_wait(|| io::copy(&mut f, &mut s)).map_err(broker_failed)?;
        if copied != bundle_len {
            return Err(failed(format!(
                "input bundle changed size during upload: expected {bundle_len}, copied {copied}"
            )));
        }
        s.flush().map_err(broker_failed)?;
    }

    let (tag, body) =
        broker_wait(|| read_frame_with_liveness(&mut s, IDLE_TIMEOUT)).map_err(broker_failed)?;
    match tag {
        IPC_TAG_REMOTE_RUN_DONE => {
            let mut r = Reader::new(&body);
            let len = r.u64().map_err(failed)? as usize;
            let mut raw = vec![0u8; len];
            broker_wait(|| s.read_exact(&mut raw)).map_err(broker_failed)?;
            RemoteRunResult::decode_le(&raw)
                .map_err(|e| CommandError::new(ErrorCode::InternalError, e))
        }
        IPC_TAG_REFUSED => Err(decode_refused(&body)),
        other => Err(failed(format!("unexpected BFI1 reply tag {other}"))),
    }
}

pub(super) fn client_run_pinned(
    root: &Path,
    session: &str,
    permit: Option<CloudPermit>,
    spec: &RunSpec,
    pin: &RemoteScenePin,
    lane: &mut dyn RenderLane,
    waiter: Option<Id>,
) -> Result<Outcome, CommandError> {
    let mut spec = spec.clone();
    spec.session = session.to_owned();
    if spec.job.as_deref() == Some("render") {
        spec.job = None;
    }
    let (mut s, scope, generation) = open_client_socket(root, session, permit.as_ref())?;
    let spec_bytes = encode_run_spec_le(&spec)
        .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;
    let pin_bytes = pin
        .encode_le()
        .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;
    let permit_str = permit.map(String::from).unwrap_or_default();
    let mut w = Writer::new();
    w.raw(&scope);
    write_opt_id(&mut w, generation);
    w.str(&permit_str)
        .and_then(|()| {
            write_opt_id(&mut w, waiter);
            w.opt_str(lane.scene_label().as_deref())
        })
        .and_then(|()| w.bytes(&spec_bytes))
        .and_then(|()| w.bytes(&pin_bytes))
        .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;

    s.set_read_timeout(Some(IDLE_TIMEOUT)).map_err(broker_failed)?;
    s.set_write_timeout(Some(IDLE_TIMEOUT)).map_err(broker_failed)?;
    write_ipc_frame(&mut s, IPC_TAG_START_REMOTE, &w.0).map_err(broker_failed)?;

    let total = spec.frames.len() as u32;
    let publication = spec.recipe.product == Product::Sequence;
    let mut delivered = 0u32;
    let mut rendered = false;
    let outcome = loop {
        if jobs::is_cancelled() {
            return Err(CommandError::new(ErrorCode::JobCancelled, "Render cancelled"));
        }
        let (tag, body) = broker_wait(|| read_frame_with_liveness(&mut s, IDLE_TIMEOUT))
            .map_err(broker_failed)?;
        match tag {
            IPC_TAG_REFUSED => return Err(decode_refused(&body)),
            IPC_TAG_VERIFIED_FRAME => {
                let mut r = Reader::new(&body);
                let unit = Unit {
                    ordinal: r.u32().map_err(failed)?,
                    frame: r.i32().map_err(failed)?,
                    recipe_index: r.u32().map_err(failed)?,
                };
                let bytes = r.u64().map_err(failed)? as usize;
                let elapsed_ms = r.u64().map_err(failed)?;
                let done = r.u32().map_err(failed)?;
                if done != delivered + 1 || done > total {
                    return Err(failed("out-of-sequence verified frame count"));
                }
                let mut png = vec![0u8; bytes];
                broker_wait(|| s.read_exact(&mut png)).map_err(broker_failed)?;
                lane.verified(unit, &png, elapsed_ms)?;
                delivered = done;
            }
            IPC_TAG_RENDERED if publication && delivered == total => {
                let mut r = Reader::new(&body);
                let mixed = read_opt_device(&mut r).map_err(failed)?;
                rendered = true;
                break mixed.map_or(Outcome::Complete, Outcome::Mixed);
            }
            IPC_TAG_COMPLETE if !publication && delivered == total => {
                let mut r = Reader::new(&body);
                let mixed = read_opt_device(&mut r).map_err(failed)?;
                break mixed.map_or(Outcome::Complete, Outcome::Mixed);
            }
            other => return Err(failed(format!("unexpected BFI1 render reply tag {other}"))),
        }
    };

    if rendered {
        let callback: ba_commands::render_plan::PublicationCallback = Box::new(move |ok| {
            let accepted = ok && !jobs::is_cancelled();
            let sent = write_ipc_frame(&mut s, IPC_TAG_PUBLISHED, &[u8::from(accepted)]);
            if !accepted {
                let _ = sent;
                return Err(publication_failed("publication aborted"));
            }
            sent.map_err(publication_failed)?;
            match read_frame_with_liveness(&mut s, IDLE_TIMEOUT).map_err(publication_failed)? {
                (IPC_TAG_COMPLETE, _) => Ok(None),
                (IPC_TAG_REFUSED, body) => Err(decode_refused(&body)),
                _ => Err(publication_failed("invalid publication receipt")),
            }
        });
        ba_commands::render_plan::install_publication(callback)
            .map_err(|e| publication_failed(e.message))?;
    }
    Ok(outcome)
}

pub(super) fn client_pull_scene(
    root: &Path,
    session: &str,
    permit: Option<CloudPermit>,
    pin: &RemoteScenePin,
    dest_path: &Path,
) -> Result<(u64, [u8; 32]), CommandError> {
    use sha2::{Digest, Sha256};
    let (mut s, scope, generation) = open_client_socket(root, session, permit.as_ref())?;
    let pin_bytes = pin
        .encode_le()
        .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;
    let permit_str = permit.map(String::from).unwrap_or_default();
    let mut w = Writer::new();
    w.raw(&scope);
    w.str(session)
        .and_then(|()| {
            write_opt_id(&mut w, generation);
            w.str(&permit_str)
        })
        .and_then(|()| w.bytes(&pin_bytes))
        .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;

    s.set_read_timeout(Some(IDLE_TIMEOUT)).map_err(broker_failed)?;
    s.set_write_timeout(Some(IDLE_TIMEOUT)).map_err(broker_failed)?;
    write_ipc_frame(&mut s, IPC_TAG_PULL_SCENE, &w.0).map_err(broker_failed)?;

    if let Some(parent) = dest_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| {
            CommandError::new(
                ErrorCode::InternalError,
                format!("creating destination dir {}: {e}", parent.display()),
            )
        })?;
    }
    let tmp_dir = dest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let tmp = tempfile::NamedTempFile::new_in(tmp_dir).map_err(|e| {
        CommandError::new(ErrorCode::InternalError, format!("creating temp scene file: {e}"))
    })?;
    let mut out = BufWriter::with_capacity(STREAM_CHUNK, tmp);
    let mut hasher = Sha256::new();
    let mut written = 0u64;
    let mut buf = vec![0u8; STREAM_CHUNK];

    let (expected_bytes, expected_sha) = loop {
        let (tag, body) = broker_wait(|| read_frame_with_liveness(&mut s, IDLE_TIMEOUT))
            .map_err(broker_failed)?;
        match tag {
            IPC_TAG_REFUSED => return Err(decode_refused(&body)),
            IPC_TAG_SCENE_CHUNK => {
                let mut r = Reader::new(&body);
                let mut rem = r.u32().map_err(failed)? as usize;
                while rem > 0 {
                    let want = rem.min(buf.len());
                    broker_wait(|| s.read_exact(&mut buf[..want])).map_err(broker_failed)?;
                    hasher.update(&buf[..want]);
                    out.write_all(&buf[..want]).map_err(|e| {
                        CommandError::new(ErrorCode::InternalError, format!("writing pulled scene: {e}"))
                    })?;
                    written += want as u64;
                    rem -= want;
                }
            }
            IPC_TAG_PULL_DONE => {
                let mut r = Reader::new(&body);
                let bytes = r.u64().map_err(failed)?;
                let sha = r.array::<32>().map_err(failed)?;
                break (bytes, sha);
            }
            other => return Err(failed(format!("unexpected BFI1 pull reply tag {other}"))),
        }
    };
    out.flush()
        .map_err(|e| CommandError::new(ErrorCode::InternalError, format!("flushing pulled scene: {e}")))?;
    let tmp = out.into_inner().map_err(|e| {
        CommandError::new(ErrorCode::InternalError, format!("flushing pulled scene: {}", e.error()))
    })?;
    let actual_sha: [u8; 32] = hasher.finalize().into();
    if written != expected_bytes || actual_sha != expected_sha {
        return Err(CommandError::new(
            ErrorCode::InternalError,
            "Pulled remote scene failed SHA-256 or length verification.",
        ));
    }
    tmp.as_file().sync_data().map_err(|e| {
        CommandError::new(ErrorCode::InternalError, format!("syncing pulled scene: {e}"))
    })?;
    tmp.persist(dest_path).map_err(|e| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("saving pulled scene to {}: {}", dest_path.display(), e.error),
        )
    })?;
    Ok((written, actual_sha))
}
/// Forward a `BFI1` binary IPC request from a paired LAN worker through Home's
/// `BCB1` cloud broker (zero local secrets, zero bake bytes crossing Home).
#[allow(clippy::too_many_arguments)]
pub(super) fn handle_worker_forward_bfi1(
    mut s: Stream,
    tag: u8,
    body: &[u8],
    root: &Path,
    stage_dir: &Path,
    network: ba_farm::endpoint::Network,
    endpoint: &ba_farm::iroh::Endpoint,
    home_addr: &std::sync::Mutex<Option<ba_farm::iroh::EndpointAddr>>,
    pending: &super::cloud_broker::PendingForwards,
    rt: &Handle,
) -> Result<()> {
    use ba_farm::cloud_broker::{
        ClientEvent, PullSceneRequest, SceneSource, SubmitExtBundle, SubmitRemoteJobRequest,
        SubmitRemoteRunRequest, pull_remote_scene, submit_remote_job, submit_remote_run,
    };
    use ba_protocol::farm::cloud_broker::{BrokerError, BrokerErrorKind};

    let names = super::names(root)?;
    let map_io = |e: io::Error| BrokerError::new(BrokerErrorKind::Cancelled, e.to_string());
    type ForwardTarget = (
        ba_protocol::farm::cloud_broker::CloudSelection,
        ba_farm::iroh::EndpointAddr,
    );
    type ForwardRefusal = (&'static str, &'static str);
    let resolve_forward = |scope: Hash,
                           permit: Option<&CloudPermit>|
     -> Result<std::result::Result<ForwardTarget, ForwardRefusal>> {
        ensure!(scope == names.scope(), "foreign broker");
        let Some(p) = permit else {
            return Ok(Err((
                "invalid_permit",
                "cloud-forward operation requires a cloud-forward permit",
            )));
        };
        let Some(sel) = pending.take(p.id()) else {
            return Ok(Err((
                "invalid_permit",
                "cloud-forward permit is missing, expired, or already consumed",
            )));
        };
        let Some(addr) = home_addr.lock().unwrap().clone() else {
            return Ok(Err((
                "unauthorized",
                "this machine is not paired with a Home broker; run `ba worker join` first",
            )));
        };
        Ok(Ok((sel, addr)))
    };

    match tag {
        IPC_TAG_REMOTE_RUN => {
            let req = decode_remote_run_req(body)?;
            let (selection, addr) = match resolve_forward(req.scope, req.permit.as_ref())? {
                Ok(pair) => pair,
                Err((reason, msg)) => return write_refused(&mut s, reason, msg, ""),
            };
            fs::create_dir_all(stage_dir)?;
            let mut staged = tempfile::NamedTempFile::new_in(stage_dir)?;
            s.set_read_timeout(Some(IDLE_TIMEOUT))?;
            s.set_write_timeout(Some(IDLE_TIMEOUT))?;
            write_ipc_frame(&mut s, IPC_TAG_UPLOAD_READY, &[])?;
            {
                let mut limited = (&mut s).take(req.bundle_len);
                let copied = io::copy(&mut limited, staged.as_file_mut())?;
                ensure!(copied == req.bundle_len, "truncated forwarded bundle upload");
                staged.as_file_mut().flush()?;
            }
            let mut ext_bundles = Vec::new();
            if !req.spec.extensions.required.is_empty() {
                let target = std::env::var("BAKU_CLOUD_TARGET")
                    .ok()
                    .map(|v| v.trim().to_owned())
                    .filter(|v| !v.is_empty())
                    .unwrap_or_else(|| "linux-x86_64".to_owned());
                let caps = ba_protocol::farm::ext::ExtCaps {
                    target,
                    has_blood: true,
                    installed: Vec::new(),
                };
                let opts = ba_farm::ext::ResolveOptions {
                    extra_sources: req.spec.extensions.sources.clone(),
                    ..Default::default()
                };
                if let Ok(mut plans) = ba_farm::ext::resolve_plan_for_targets(
                    &req.spec.extensions.required,
                    &[caps],
                    &opts,
                ) && let Some(plan) = plans.pop()
                {
                    for b in plan.local_bundles {
                        ext_bundles.push(SubmitExtBundle {
                            id: b.id.clone(),
                            target: b.target.clone(),
                            bytes: b.bytes.clone(),
                        });
                    }
                }
            }
            s.set_read_timeout(None)?;
            let cancel = ba_farm::CancellationToken::new();
            let input = Arc::new(s.try_clone()?);
            let reader = input.clone();
            let pump_cancel = cancel.clone();
            let pump = thread::spawn(move || {
                let mut r = &*reader;
                let mut buf = [0u8; 16];
                while let Ok(n) = r.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                }
                pump_cancel.cancel();
            });
            let outcome = rt.block_on(submit_remote_run(
                network,
                endpoint,
                addr,
                SubmitRemoteRunRequest {
                    selection,
                    session: req.session,
                    bundle: SceneSource::File(staged.path().to_path_buf()),
                    ext_bundles,
                },
                cancel,
                |ev| match ev {
                    ClientEvent::Progress(p) => {
                        write_heartbeat(&mut s, p.uploaded_bytes, p.peer_bytes, p.done)
                            .map_err(map_io)
                    }
                    ClientEvent::Accepted(_) | ClientEvent::Diagnostic(_) => {
                        write_heartbeat(&mut s, 0, 0, 0).map_err(map_io)
                    }
                    ClientEvent::VerifiedFrame { .. } => Ok(()),
                },
            ));
            let res = match outcome {
                Ok(result) => {
                    let encoded = result.encode_le().map_err(anyhow::Error::msg)?;
                    let mut w = Writer::new();
                    w.u64(encoded.len() as u64);
                    write_ipc_frame(&mut s, IPC_TAG_REMOTE_RUN_DONE, &w.0)?;
                    s.write_all(&encoded)?;
                    s.flush()?;
                    Ok(())
                }
                Err(err) => write_refused(&mut s, err.kind.as_str(), &err.message, ""),
            };
            drop(staged);
            transport::interrupt(&input, Shutdown::Both);
            let _ = pump.join();
            res
        }
        IPC_TAG_START_REMOTE => {
            let req = decode_start_remote_req(body)?;
            let (selection, addr) = match resolve_forward(req.scope, req.permit.as_ref())? {
                Ok(pair) => pair,
                Err((reason, msg)) => return write_refused(&mut s, reason, msg, ""),
            };
            let publication = req.spec.recipe.product == Product::Sequence;
            let total = req.spec.frames.len() as u32;
            s.set_read_timeout(None)?;
            s.set_write_timeout(Some(IDLE_TIMEOUT))?;
            let cancel = ba_farm::CancellationToken::new();
            let (pub_tx, pub_rx) = mpsc::sync_channel::<bool>(1);
            let input = Arc::new(s.try_clone()?);
            let reader = input.clone();
            let pump_cancel = cancel.clone();
            let pump = thread::spawn(move || {
                let mut r = &*reader;
                let mut acknowledged = false;
                while let Ok((ctag, cbody)) = read_ipc_frame(&mut r) {
                    if ctag == IPC_TAG_PUBLISHED {
                        acknowledged = true;
                        let _ = pub_tx.try_send(cbody.first().copied() == Some(1));
                        break;
                    }
                    if ctag != IPC_TAG_CLIENT_ALIVE {
                        break;
                    }
                }
                if !acknowledged {
                    pump_cancel.cancel();
                }
            });
            let mut delivered = 0u32;
            let mut diagnostics = Vec::new();
            let outcome = rt.block_on(submit_remote_job(
                network,
                endpoint,
                addr,
                SubmitRemoteJobRequest {
                    selection,
                    scene_label: req.scene_label,
                    spec: req.spec,
                    pin: req.pin,
                },
                cancel,
                |ev| match ev {
                    ClientEvent::Progress(p) => {
                        write_heartbeat(&mut s, p.uploaded_bytes, p.peer_bytes, p.done)
                            .map_err(map_io)
                    }
                    ClientEvent::Accepted(_) => write_heartbeat(&mut s, 0, 0, 0).map_err(map_io),
                    ClientEvent::Diagnostic(msg) => {
                        diagnostics.push(msg);
                        write_heartbeat(&mut s, 0, 0, delivered).map_err(map_io)
                    }
                    ClientEvent::VerifiedFrame { meta, data } => {
                        delivered += 1;
                        let mut w = Writer::new();
                        w.u32(meta.unit.ordinal);
                        w.i32(meta.unit.frame);
                        w.u32(meta.unit.recipe_index);
                        w.u64(data.len() as u64);
                        w.u64(meta.elapsed_ms);
                        w.u32(delivered);
                        write_ipc_frame(&mut s, IPC_TAG_VERIFIED_FRAME, &w.0).map_err(map_io)?;
                        s.write_all(&data).map_err(map_io)?;
                        s.flush().map_err(map_io)
                    }
                },
            ));
            let res = match outcome {
                Ok(done) if delivered == total => {
                    if publication {
                        let mut rw = Writer::new();
                        write_opt_device(&mut rw, done.complete.mixed_device);
                        write_ipc_frame(&mut s, IPC_TAG_RENDERED, &rw.0)?;
                        let _ = pub_rx.recv_timeout(IDLE_TIMEOUT);
                    }
                    let mut cw = Writer::new();
                    write_opt_device(&mut cw, done.complete.mixed_device);
                    write_ipc_frame(&mut s, IPC_TAG_COMPLETE, &cw.0)?;
                    Ok(())
                }
                Ok(_) => write_refused(
                    &mut s,
                    "render_failed",
                    &format!("Home completed forwarded render with {delivered}/{total} frames"),
                    "",
                ),
                Err(err) => {
                    let mut msg = err.message;
                    if !diagnostics.is_empty() {
                        msg.push('\n');
                        msg.push_str(&diagnostics.join("\n"));
                    }
                    write_refused(&mut s, err.kind.as_str(), &msg, "")
                }
            };
            transport::interrupt(&input, Shutdown::Both);
            let _ = pump.join();
            res
        }
        IPC_TAG_PULL_SCENE => {
            let req = decode_pull_scene_req(body)?;
            let (selection, addr) = match resolve_forward(req.scope, req.permit.as_ref())? {
                Ok(pair) => pair,
                Err((reason, msg)) => return write_refused(&mut s, reason, msg, ""),
            };
            fs::create_dir_all(stage_dir)?;
            let tmp = tempfile::NamedTempFile::new_in(stage_dir)?;
            let tmp_path = tmp.into_temp_path();
            s.set_read_timeout(None)?;
            s.set_write_timeout(Some(IDLE_TIMEOUT))?;
            let cancel = ba_farm::CancellationToken::new();
            let outcome = rt.block_on(pull_remote_scene(
                network,
                endpoint,
                addr,
                PullSceneRequest {
                    selection,
                    session: req.session,
                    pin: req.pin,
                    dest: tmp_path.to_path_buf(),
                },
                cancel,
                |ev| match ev {
                    ClientEvent::Progress(p) => {
                        write_heartbeat(&mut s, p.uploaded_bytes, p.peer_bytes, p.done)
                            .map_err(map_io)
                    }
                    ClientEvent::Accepted(_) | ClientEvent::Diagnostic(_) => {
                        write_heartbeat(&mut s, 0, 0, 0).map_err(map_io)
                    }
                    ClientEvent::VerifiedFrame { .. } => Ok(()),
                },
            ));
            match outcome {
                Ok(done) => stream_file_as_chunks(&mut s, &tmp_path, done.bytes, &done.sha256),
                Err(err) => write_refused(&mut s, err.kind.as_str(), &err.message, ""),
            }
        }
        other => bail!("unknown BFI1 request tag {other}"),
    }
}
