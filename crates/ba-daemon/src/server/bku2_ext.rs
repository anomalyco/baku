//! Persistent multiplexed `BKU2` binary session handlers for generic `ba-ext` v2
//! operations, binary `state_slots` co-editing (`Topic::ExtState` push + `ActionOp::ExtStateGet/Set`),
//! declarative `BPN2` panels, `BOV1` overlays, and 120 Hz Ephemeral drags.
//!
//! 100% zero JSON on the wire or hot path. 100% domain-agnostic.

use super::Shared;
use ba_ext::native_v2::{NativeExtError, encode_ext_list_v2};
use ba_ffi::ext::native_ext_registry;
use ba_ui_rpc::bku2::{self, ActorRole, ExtStateSyncEntry, Frame, StateFrame, Topic};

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
}

#[derive(Debug)]
pub(crate) struct ExtV2RpcReply {
    pub rev: u64,
    pub value: Vec<u8>,
    pub state_broadcast: Option<ExtStateSyncEntry>,
}

/// Render a native extension failure without hiding a trap's target/code/detail.
fn ext_error_text(error: NativeExtError) -> String {
    match error {
        NativeExtError::Trapped {
            target,
            code,
            detail,
        } => format!("extension call '{target}' trapped (code {code}): {detail}"),
        other => other.to_string(),
    }
}

/// Broadcast a binary `Topic::ExtState` update to every subscribed `BKU2` peer.
pub(crate) fn broadcast_ext_state(shared: &Shared, rev: u64, entry: ExtStateSyncEntry) {
    let body = bku2::encode_ext_state_sync(&[entry]);
    let frame = Frame::State(StateFrame {
        topic: Topic::ExtState,
        rev,
        base_rev: rev.saturating_sub(1),
        acked_seq: 0,
        trace_id: 0,
        actor_role: ActorRole::Agent,
        superseded: 0,
        body,
        refs: Vec::new(),
        inline: Vec::new(),
    });
    let mut subs = shared
        .bku2_ext_subs
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    subs.retain(|weak| {
        let Some(writer) = weak.upgrade() else {
            return false;
        };
        if writer.is_closed() {
            return false;
        }
        writer.enqueue(&frame).is_ok()
    });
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
            let engine_cp = engine.checkpoint();
            let deferred = engine.defer_edit_no_flush(|eng| {
                Ok(ba_ffi::with_engine_scene(eng, |scene_handle| {
                    reg.call_op(&op_name, scene_handle, &req)
                }))
            });
            let (call_result, edited) = deferred
                .map_err(|e| ("INTERNAL_ERROR".to_owned(), e.to_string()))?;
            let resp = match call_result {
                Ok(resp) => resp,
                Err(e) => {
                    let _ = engine.restore(&engine_cp);
                    return Err(("EXT_CALL_FAILED".to_owned(), ext_error_text(e)));
                }
            };
            if (edited || engine.is_dirty())
                && let Err(e) = engine.flush_deferred()
            {
                let _ = engine.restore(&engine_cp);
                return Err(("INTERNAL_ERROR".to_owned(), e.to_string()));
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
                .map_err(|e| ("EXT_PANEL_FAILED".to_owned(), ext_error_text(e)))?;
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
                    .map_err(|e| ("EXT_OVERLAY_EVENT_FAILED".to_owned(), ext_error_text(e)))?;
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
                .map_err(|e| ("EXT_OVERLAY_FAILED".to_owned(), ext_error_text(e)))?;
            Ok(ExtV2RpcReply {
                rev: state.command_count,
                value: bku2::encode_ext_overlay_v2_reply(&bov1, &updated_state),
                state_broadcast,
            })
        }
    }
}