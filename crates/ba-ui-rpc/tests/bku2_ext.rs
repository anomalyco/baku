use ba_ui_rpc::bku2::{
    self, Action, ActionOp, ActorRole, ChunkAssembler, Control, Ephemeral, EphemeralKind,
    EphemeralPayload, ExtStateSyncEntry, Frame, FrameKind, Hello, PriorityScheduler, Reply,
    ReplyStatus, StateFrame, Topic,
};
use std::io::Cursor;

fn roundtrip_frame(frame: &Frame) -> Frame {
    let mut sched = PriorityScheduler::new();
    sched.enqueue(frame).unwrap();
    let mut wire = Vec::new();
    while let Some(chunk) = sched.pop_next_chunk().unwrap() {
        chunk.write_to(&mut wire).unwrap();
    }
    let mut cur = Cursor::new(wire);
    let mut asm = ChunkAssembler::new();
    while let Some((hdr, payload)) = bku2::read_chunk_plain(&mut cur).unwrap() {
        #[cfg(unix)]
        let res = asm.push_chunk(hdr, &payload, None).unwrap();
        #[cfg(not(unix))]
        let res = asm.push_chunk(hdr, &payload).unwrap();
        if let Some(inb) = res {
            return inb.frame;
        }
    }
    panic!("frame did not reassemble");
}

#[test]
fn bku2_generic_ext_frames_roundtrip_zero_json() {
    let hello = Hello {
        proto: bku2::PROTO_VERSION,
        schema_hash: bku2::SCHEMA_HASH,
        caps: 0x0f,
        inline_limit: bku2::DEFAULT_INLINE_LIMIT,
        credit_bytes: bku2::DEFAULT_CREDIT_BYTES,
        auth_cap: vec![0xaa; 32],
    };
    assert_eq!(roundtrip_frame(&Frame::Hello(hello.clone())), Frame::Hello(hello));

    let sub = Control::Subscribe {
        topic: Topic::ExtState,
        subject: "default".into(),
        max_hz: 120,
        base_rev: 0,
    };
    assert_eq!(roundtrip_frame(&Frame::Control(sub.clone())), Frame::Control(sub));

    let state_bytes = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let hash = [0x42u8; 32];
    let sync = StateFrame {
        topic: Topic::ExtState,
        rev: 7,
        base_rev: 6,
        acked_seq: 3,
        trace_id: 99,
        actor_role: ActorRole::Agent,
        superseded: 0,
        body: bku2::encode_ext_state_sync(&[ExtStateSyncEntry {
            entity: "BoxA".into(),
            slot_id: "baku.test_ext.box.v1".into(),
            blake3: hash,
            bytes: state_bytes.clone(),
        }]),
        refs: Vec::new(),
        inline: Vec::new(),
    };
    let Frame::State(dec_sync) = roundtrip_frame(&Frame::State(sync)) else {
        panic!("expected State frame");
    };
    assert_eq!(dec_sync.topic, Topic::ExtState);
    let entries = bku2::decode_ext_state_sync(&dec_sync.body).unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].entity, "BoxA");
    assert_eq!(entries[0].bytes, state_bytes);

    let act = Action {
        seq: 42,
        trace_id: 1001,
        topic: Topic::ExtState,
        coalesce_key: 0,
        idempotency_key: None,
        op: ActionOp::ExtStateSet.as_u16(),
        args: bku2::encode_ext_state_set_args("BoxA", "baku.test_ext.box.v1", &state_bytes),
    };
    let decoded_act = roundtrip_frame(&Frame::Action(act.clone()));
    assert_eq!(decoded_act.kind(), FrameKind::Action);
    let Frame::Action(act2) = decoded_act else {
        panic!("expected Action");
    };
    assert_eq!(act2, act);
    let (ent, slot, raw) = bku2::decode_ext_state_set_args(&act2.args).unwrap();
    assert_eq!(ent, "BoxA");
    assert_eq!(slot, "baku.test_ext.box.v1");
    assert_eq!(raw, state_bytes);

    let rep = Reply::ok(42, 1001, 8, Some(bku2::encode_ext_state_set_reply(hash, 8)));
    let Frame::Reply(rep2) = roundtrip_frame(&Frame::Reply(rep)) else {
        panic!("expected Reply");
    };
    assert_eq!(rep2.status, ReplyStatus::Ok);
    let (h2, l2) = bku2::decode_ext_state_set_reply(rep2.value.as_deref().unwrap()).unwrap();
    assert_eq!(h2, hash);
    assert_eq!(l2, 8);

    let ephem = Ephemeral {
        topic: Topic::ExtState,
        key: 1,
        seq: 10,
        acked_seq: 9,
        trace_id: 55,
        kind: EphemeralKind::ExtState,
        meta: bku2::encode_ephem_ext_state_meta("BoxA", "baku.test_ext.box.v1"),
        payload: EphemeralPayload::Inline(state_bytes.clone()),
    };
    assert_eq!(roundtrip_frame(&Frame::Ephemeral(ephem.clone())), Frame::Ephemeral(ephem));

    let _ = (ActionOp::ExtStateGet, ActionOp::ExtOpCall);
}