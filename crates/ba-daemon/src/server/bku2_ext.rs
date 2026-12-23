//! Persistent multiplexed `BKU2` binary session handler for generic `ba-ext` v2
//! operations, binary `state_slots` co-editing (`TOPIC_EXT_STATE` push + `ACT_EXT_STATE_GET/SET`),
//! declarative `BPN2` panels, `BOV1` overlays, and 120 Hz Ephemeral drags.
//!
//! 100% zero JSON on the wire or hot path. 100% domain-agnostic.

use super::{ActorMsg, ServerOptions, Shared};
use ba_ext::native_v2::encode_ext_list_v2;
use ba_ffi::ext::native_ext_registry;
use ba_protocol::transport::Stream;
use ba_ui_rpc::bku2::{
    self, ACT_EXT_OP_CALL, ACT_EXT_OVERLAY_V2, ACT_EXT_PANEL_V2, ACT_EXT_STATE_GET,
    ACT_EXT_STATE_SET, ACT_EXT_V2_LIST, ACT_SET_FRAME, ActionFrame, Control, EPHEM_EXT_OVERLAY,
    EPHEM_EXT_STATE, EphemeralFrame, ExtStateSyncEntry, FRAME_ACTION, FRAME_CONTROL,
    FRAME_EPHEMERAL, FRAME_HELLO, FRAME_REPLY, FRAME_STATE, Hello, PRIO_CONTROL, PRIO_INTERACTIVE,
    ReplyFrame, StateFrame, TOPIC_EXT_STATE,
};
use std::io::Write;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread;

#[derive(Debug)]
pub(crate) enum ExtV2Rpc {
    List,
    StateGet {
        entity: String,
        slot_id: String,
    },
    StateSet {
        entity: String,
        slot_id: String,
        bytes: Vec<u8>,
        ephemeral: bool,
    },
    OpCall {
        op_name: String,
        req: Vec<u8>,
    },
    PanelV2 {
        panel_id: String,
        entity: String,
    },
    OverlayV2 {
        overlay_id: String,
        entity: String,
        frame: f32,
        event: Vec<u8>,
    },
    SetFrame {
        frame: i32,
    },
}

#[derive(Debug)]
pub(crate) struct ExtV2RpcReply {
    pub rev: u64,
    pub value: Vec<u8>,
    pub state_broadcast: Option<ExtStateSyncEntry>,
}

/// Broadcast a binary `TOPIC_EXT_STATE` update to every subscribed `BKU2` peer.
pub(crate) fn broadcast_ext_state(shared: &Shared, rev: u64, entry: ExtStateSyncEntry) {
    let body = bku2::encode_ext_state_sync(&[entry]);
    let frame = StateFrame {
        topic: TOPIC_EXT_STATE,
        rev,
        base_rev: rev.saturating_sub(1),
        acked_seq: 0,
        trace_id: 0,
        actor_role: 1,
        superseded: 0,
        body,
    };
    let encoded = frame.encode();
    let mut subs = shared
        .bku2_ext_subs
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    subs.retain(|tx| tx.send(encoded.clone()).is_ok());
}

/// Serve a `BKU2` binary session after `"BKU2"` preface was already consumed by `binary::detect`.
pub(super) fn serve(
    writer: Stream,
    reader: Arc<Stream>,
    shared: &Arc<Shared>,
    tx: &Sender<ActorMsg>,
    opts: &Arc<ServerOptions>,
) {
    let writer = Arc::new(Mutex::new(writer));
    let mut r = reader.as_ref();
    let mut next_stream_id: u32 = 1;
    let mut alloc_sid = || {
        let id = next_stream_id;
        next_stream_id = next_stream_id.wrapping_add(1).max(1);
        id
    };

    // 1. Expect Hello frame
    let Ok(Some((kind, payload))) = bku2::read_frame(&mut r) else {
        return;
    };
    if kind != FRAME_HELLO {
        return;
    }
    let Ok(client_hello) = Hello::decode(&payload) else {
        return;
    };
    if let Some(expected_tok) = opts.token.as_deref()
        && !client_hello.auth_cap.is_empty()
        && client_hello.auth_cap.as_slice() != expected_tok.as_bytes()
    {
        return;
    }

    let server_hello = Hello {
        proto: bku2::PROTO_VERSION,
        schema_hash: bku2::SCHEMA_HASH,
        caps: client_hello.caps,
        inline_limit: bku2::DEFAULT_INLINE_LIMIT,
        credit_bytes: bku2::DEFAULT_CREDIT_BYTES,
        auth_cap: Vec::new(),
    };
    {
        let mut w = writer.lock().unwrap_or_else(|e| e.into_inner());
        if bku2::write_frame(
            &mut *w,
            FRAME_HELLO,
            PRIO_CONTROL,
            0,
            alloc_sid(),
            &server_hello.encode(),
        )
        .is_err()
        {
            return;
        }
    }

    // Background writer thread for asynchronous TOPIC_EXT_STATE broadcasts to this client.
    let (push_tx, push_rx) = mpsc::channel::<Vec<u8>>();
    let push_writer = Arc::clone(&writer);
    let push_thread = thread::spawn(move || {
        let mut sid: u32 = 1_000_000;
        while let Ok(state_payload) = push_rx.recv() {
            sid = sid.wrapping_add(1).max(1_000_000);
            let mut w = push_writer.lock().unwrap_or_else(|e| e.into_inner());
            if bku2::write_frame(&mut *w, FRAME_STATE, PRIO_INTERACTIVE, 1, sid, &state_payload)
                .is_err()
            {
                break;
            }
            let _ = w.flush();
        }
    });

    let mut subscribed_ext_state = false;

    while !shared.shutdown.load(Ordering::SeqCst) {
        let frame = match bku2::read_frame(&mut r) {
            Ok(Some(f)) => f,
            Ok(None) | Err(_) => break,
        };
        let (fkind, fpayload) = frame;
        match fkind {
            FRAME_CONTROL => {
                if let Ok(Control::Subscribe { topic, .. }) = Control::decode(&fpayload)
                    && topic == TOPIC_EXT_STATE
                    && !subscribed_ext_state
                {
                    subscribed_ext_state = true;
                    shared
                        .bku2_ext_subs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(push_tx.clone());
                }
            }
            FRAME_EPHEMERAL => {
                if let Ok(ep) = EphemeralFrame::decode(&fpayload) {
                    match ep.kind {
                        EPHEM_EXT_STATE => {
                            if let Ok((entity, slot_id)) = bku2::decode_ephem_ext_state_meta(&ep.meta) {
                                let (rtx, rrx) = mpsc::channel();
                                if tx
                                    .send(ActorMsg::ExtV2 {
                                        op: ExtV2Rpc::StateSet {
                                            entity,
                                            slot_id,
                                            bytes: ep.data,
                                            ephemeral: true,
                                        },
                                        reply: rtx,
                                    })
                                    .is_ok()
                                    && let Ok(Ok(rep)) = rrx.recv()
                                    && let Some(entry) = rep.state_broadcast
                                {
                                    broadcast_ext_state(shared, rep.rev, entry);
                                }
                            }
                        }
                        EPHEM_EXT_OVERLAY => {
                            if let Ok((overlay_id, entity)) =
                                bku2::decode_ephem_ext_state_meta(&ep.meta)
                            {
                                let (rtx, rrx) = mpsc::channel();
                                if tx
                                    .send(ActorMsg::ExtV2 {
                                        op: ExtV2Rpc::OverlayV2 {
                                            overlay_id,
                                            entity,
                                            frame: 0.0,
                                            event: ep.data,
                                        },
                                        reply: rtx,
                                    })
                                    .is_ok()
                                    && let Ok(Ok(rep)) = rrx.recv()
                                    && let Some(entry) = rep.state_broadcast
                                {
                                    broadcast_ext_state(shared, rep.rev, entry);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            FRAME_ACTION => {
                let Ok(act) = ActionFrame::decode(&fpayload) else {
                    break;
                };
                let rpc = match act.op {
                    ACT_EXT_V2_LIST => Ok(ExtV2Rpc::List),
                    ACT_EXT_STATE_GET => bku2::decode_ext_state_get_args(&act.args)
                        .map(|(entity, slot_id)| ExtV2Rpc::StateGet { entity, slot_id }),
                    ACT_EXT_STATE_SET => bku2::decode_ext_state_set_args(&act.args).map(
                        |(entity, slot_id, bytes)| ExtV2Rpc::StateSet {
                            entity,
                            slot_id,
                            bytes,
                            ephemeral: false,
                        },
                    ),
                    ACT_EXT_OP_CALL => bku2::decode_ext_op_call_args(&act.args)
                        .map(|(op_name, req)| ExtV2Rpc::OpCall { op_name, req }),
                    ACT_EXT_PANEL_V2 => bku2::decode_ext_panel_v2_args(&act.args)
                        .map(|(panel_id, entity)| ExtV2Rpc::PanelV2 { panel_id, entity }),
                    ACT_EXT_OVERLAY_V2 => bku2::decode_ext_overlay_v2_args(&act.args).map(
                        |(overlay_id, entity, frame, event)| ExtV2Rpc::OverlayV2 {
                            overlay_id,
                            entity,
                            frame,
                            event,
                        },
                    ),
                    ACT_SET_FRAME => {
                        if act.args.len() == 4 {
                            Ok(ExtV2Rpc::SetFrame {
                                frame: i32::from_le_bytes(act.args.as_slice().try_into().unwrap()),
                            })
                        } else {
                            Err(std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "bad frame args",
                            ))
                        }
                    }
                    _ => Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "unsupported BKU2 action op",
                    )),
                };
                let reply_frame = match rpc {
                    Ok(op) => {
                        let (rtx, rrx) = mpsc::channel();
                        if tx.send(ActorMsg::ExtV2 { op, reply: rtx }).is_err() {
                            ReplyFrame::err(
                                act.seq,
                                act.trace_id,
                                0,
                                "DAEMON_STOPPING",
                                "daemon actor closed",
                            )
                        } else {
                            match rrx.recv() {
                                Ok(Ok(rep)) => {
                                    if let Some(entry) = rep.state_broadcast {
                                        broadcast_ext_state(shared, rep.rev, entry);
                                    }
                                    ReplyFrame::ok(act.seq, act.trace_id, rep.rev, rep.value)
                                }
                                Ok(Err((code, msg))) => {
                                    ReplyFrame::err(act.seq, act.trace_id, 0, &code, &msg)
                                }
                                Err(_) => ReplyFrame::err(
                                    act.seq,
                                    act.trace_id,
                                    0,
                                    "INTERNAL_ERROR",
                                    "actor dropped reply",
                                ),
                            }
                        }
                    }
                    Err(e) => ReplyFrame::err(
                        act.seq,
                        act.trace_id,
                        0,
                        "INVALID_ARGUMENT",
                        &e.to_string(),
                    ),
                };
                let mut w = writer.lock().unwrap_or_else(|e| e.into_inner());
                if bku2::write_frame(
                    &mut *w,
                    FRAME_REPLY,
                    PRIO_INTERACTIVE,
                    1,
                    alloc_sid(),
                    &reply_frame.encode(),
                )
                .is_err()
                {
                    break;
                }
            }
            _ => {}
        }
    }

    drop(push_tx);
    let _ = push_thread.join();
}

/// Execute one `ExtV2Rpc` on the main daemon actor thread (100% zero JSON!).
pub(crate) fn execute_on_actor(
    engine: &mut ba_core::dom::NativeEngine,
    state: &mut ba_commands::SessionState,
    op: ExtV2Rpc,
) -> Result<ExtV2RpcReply, (String, String)> {
    let reg = native_ext_registry();
    if reg.list().is_empty() {
        let _ = ba_commands::handlers::ext_v2::ensure_discovered(
            &[],
            state.extensions_project.as_deref(),
        );
    }
    match op {
        ExtV2Rpc::List => {
            let bytes = encode_ext_list_v2(&reg.list());
            Ok(ExtV2RpcReply {
                rev: state.command_count,
                value: bytes,
                state_broadcast: None,
            })
        }
        ExtV2Rpc::StateGet { entity, slot_id } => {
            let found = ba_commands::handlers::ext_v2::read_engine_state_slot(
                engine, &entity, &slot_id,
            )
            .map_err(|e| (format!("{:?}", e.code), e.message))?;
            let (present, hash, bytes) = match found {
                Some(b) => (true, *blake3::hash(&b).as_bytes(), b),
                None => (false, [0u8; 32], Vec::new()),
            };
            Ok(ExtV2RpcReply {
                rev: state.command_count,
                value: bku2::encode_ext_state_get_reply(present, hash, &bytes),
                state_broadcast: None,
            })
        }
        ExtV2Rpc::StateSet {
            entity,
            slot_id,
            bytes,
            ephemeral,
        } => {
            let hash = ba_commands::handlers::ext_v2::write_engine_state_slot(
                engine, &entity, &slot_id, &bytes,
            )
            .map_err(|e| (format!("{:?}", e.code), e.message))?;
            if let Some(bs) = state.blood_scene.as_ref() {
                let c_ent = std::ffi::CString::new(entity.as_str()).unwrap_or_default();
                let c_slot = std::ffi::CString::new(slot_id.as_str()).unwrap_or_default();
                unsafe {
                    let _ = ba_ffi::ba_ext_state_set(
                        bs.scene.handle(),
                        c_ent.as_ptr(),
                        c_slot.as_ptr(),
                        bytes.as_ptr(),
                        bytes.len(),
                    );
                }
            }
            if !ephemeral {
                state.dirty = true;
                state.command_count += 1;
            }
            Ok(ExtV2RpcReply {
                rev: state.command_count,
                value: bku2::encode_ext_state_set_reply(hash, bytes.len() as u32),
                state_broadcast: Some(ExtStateSyncEntry {
                    entity,
                    slot_id,
                    blake3: hash,
                    bytes,
                }),
            })
        }
        ExtV2Rpc::OpCall { op_name, req } => {
            let scene_handle = if let Some(bs) = state.blood_scene.as_ref() {
                bs.scene.handle()
            } else {
                let scene = ba_ffi::LiveScene::new()
                    .map_err(|m| ("INTERNAL_ERROR".to_owned(), m))?;
                let h = scene.handle();
                let digest = *blake3::hash(engine.exact_save()).as_bytes();
                state.blood_scene = Some(ba_commands::handlers::blood::BloodSceneState {
                    scene,
                    synced_engine_digest: digest,
                });
                h
            };
            let resp = reg
                .call_op(&op_name, scene_handle, &req)
                .map_err(|e| ("EXT_CALL_FAILED".to_owned(), e.to_string()))?;
            if let Some(bs) = state.blood_scene.as_mut() {
                let _ = bs.scene.sync_to_engine(engine);
                bs.synced_engine_digest = *blake3::hash(engine.exact_save()).as_bytes();
            }
            state.dirty = true;
            state.command_count += 1;
            Ok(ExtV2RpcReply {
                rev: state.command_count,
                value: bku2::encode_ext_op_call_reply(&resp),
                state_broadcast: None,
            })
        }
        ExtV2Rpc::PanelV2 { panel_id, entity } => {
            let slot_bytes = if let Some(slot_id) = reg.slot_id_for_panel(&panel_id) {
                match ba_commands::handlers::ext_v2::read_engine_state_slot(
                    engine, &entity, &slot_id,
                )
                .map_err(|e| (format!("{:?}", e.code), e.message))?
                {
                    Some(b) => b,
                    None => reg.default_state(&slot_id).unwrap_or_default(),
                }
            } else {
                Vec::new()
            };
            let bpn2 = reg
                .build_panel(&panel_id, &slot_bytes)
                .map_err(|e| ("EXT_PANEL_FAILED".to_owned(), e.to_string()))?;
            Ok(ExtV2RpcReply {
                rev: state.command_count,
                value: bpn2,
                state_broadcast: None,
            })
        }
        ExtV2Rpc::OverlayV2 {
            overlay_id,
            entity,
            frame,
            event,
        } => {
            let slot_id = reg.slot_id_for_overlay(&overlay_id);
            let mut slot_bytes = if let Some(ref sid) = slot_id {
                match ba_commands::handlers::ext_v2::read_engine_state_slot(engine, &entity, sid)
                    .map_err(|e| (format!("{:?}", e.code), e.message))?
                {
                    Some(b) => b,
                    None => reg.default_state(sid).unwrap_or_default(),
                }
            } else {
                Vec::new()
            };
            let mut updated_state = Vec::new();
            let mut state_broadcast = None;
            if !event.is_empty() {
                updated_state = reg
                    .overlay_event(&overlay_id, &slot_bytes, &event)
                    .map_err(|e| ("EXT_OVERLAY_EVENT_FAILED".to_owned(), e.to_string()))?;
                if !updated_state.is_empty() {
                    if let Some(ref sid) = slot_id {
                        let hash = ba_commands::handlers::ext_v2::write_engine_state_slot(
                            engine,
                            &entity,
                            sid,
                            &updated_state,
                        )
                        .map_err(|e| (format!("{:?}", e.code), e.message))?;
                        state_broadcast = Some(ExtStateSyncEntry {
                            entity: entity.clone(),
                            slot_id: sid.clone(),
                            blake3: hash,
                            bytes: updated_state.clone(),
                        });
                    }
                    slot_bytes = updated_state.clone();
                }
            }
            let bov1 = reg
                .build_overlay(&overlay_id, &slot_bytes, frame)
                .map_err(|e| ("EXT_OVERLAY_FAILED".to_owned(), e.to_string()))?;
            Ok(ExtV2RpcReply {
                rev: state.command_count,
                value: bku2::encode_ext_overlay_v2_reply(&bov1, &updated_state),
                state_broadcast,
            })
        }
        ExtV2Rpc::SetFrame { frame } => {
            engine
                .frame_set(frame)
                .map_err(|e| ("ENGINE_ERROR".to_owned(), e.to_string()))?;
            state.command_count += 1;
            Ok(ExtV2RpcReply {
                rev: state.command_count,
                value: frame.to_le_bytes().to_vec(),
                state_broadcast: None,
            })
        }
    }
}