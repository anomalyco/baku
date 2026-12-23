use ba_ui_rpc::bku2::{
    self, ACT_EXT_OP_CALL, ACT_EXT_STATE_GET, ACT_EXT_STATE_SET, ActionFrame, Control,
    EPHEM_EXT_STATE, EphemeralFrame, ExtStateSyncEntry, FRAME_ACTION, FRAME_REPLY, Hello,
    PRIO_INTERACTIVE, ReplyFrame, StateFrame, TOPIC_EXT_STATE,
};
use std::io::Cursor;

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
    assert_eq!(Hello::decode(&hello.encode()).unwrap(), hello);

    let sub = Control::Subscribe {
        topic: TOPIC_EXT_STATE,
        subject: "default".into(),
        max_hz: 120,
        base_rev: 0,
    };
    assert_eq!(Control::decode(&sub.encode()).unwrap(), sub);

    let state_bytes = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let hash = [0x42u8; 32];
    let sync = StateFrame {
        topic: TOPIC_EXT_STATE,
        rev: 7,
        base_rev: 6,
        acked_seq: 3,
        trace_id: 99,
        actor_role: 1,
        superseded: 0,
        body: bku2::encode_ext_state_sync(&[ExtStateSyncEntry {
            entity: "BoxA".into(),
            slot_id: "baku.test_ext.box.v1".into(),
            blake3: hash,
            bytes: state_bytes.clone(),
        }]),
    };
    let dec_sync = StateFrame::decode(&sync.encode()).unwrap();
    let entries = bku2::decode_ext_state_sync(&dec_sync.body).unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].entity, "BoxA");
    assert_eq!(entries[0].bytes, state_bytes);

    let act = ActionFrame {
        seq: 42,
        trace_id: 1001,
        topic: TOPIC_EXT_STATE,
        coalesce_key: 0,
        idempotency_key: None,
        op: ACT_EXT_STATE_SET,
        args: bku2::encode_ext_state_set_args("BoxA", "baku.test_ext.box.v1", &state_bytes),
    };
    let mut wire = Vec::new();
    bku2::write_frame(&mut wire, FRAME_ACTION, PRIO_INTERACTIVE, 1, 1, &act.encode()).unwrap();
    let mut cur = Cursor::new(wire);
    let (kind, payload) = bku2::read_frame(&mut cur).unwrap().unwrap();
    assert_eq!(kind, FRAME_ACTION);
    let act2 = ActionFrame::decode(&payload).unwrap();
    assert_eq!(act2, act);
    let (ent, slot, raw) = bku2::decode_ext_state_set_args(&act2.args).unwrap();
    assert_eq!(ent, "BoxA");
    assert_eq!(slot, "baku.test_ext.box.v1");
    assert_eq!(raw, state_bytes);

    let rep = ReplyFrame::ok(42, 1001, 8, bku2::encode_ext_state_set_reply(hash, 8));
    let mut rwire = Vec::new();
    bku2::write_frame(&mut rwire, FRAME_REPLY, PRIO_INTERACTIVE, 1, 2, &rep.encode()).unwrap();
    let (rk, rp) = bku2::read_frame(&mut Cursor::new(rwire)).unwrap().unwrap();
    assert_eq!(rk, FRAME_REPLY);
    let rep2 = ReplyFrame::decode(&rp).unwrap();
    let (h2, l2) = bku2::decode_ext_state_set_reply(rep2.value.as_deref().unwrap()).unwrap();
    assert_eq!(h2, hash);
    assert_eq!(l2, 8);

    let ephem = EphemeralFrame {
        topic: TOPIC_EXT_STATE,
        key: 1,
        seq: 10,
        acked_seq: 9,
        trace_id: 55,
        kind: EPHEM_EXT_STATE,
        meta: bku2::encode_ephem_ext_state_meta("BoxA", "baku.test_ext.box.v1"),
        data: state_bytes.clone(),
    };
    assert_eq!(EphemeralFrame::decode(&ephem.encode_inline()).unwrap(), ephem);

    let _ = (ACT_EXT_STATE_GET, ACT_EXT_OP_CALL);
}