//! The wire format is tied to `PROTOCOL_VERSION`: a change to it (an error code, a frame kind,
//! an envelope field) fails this test until the version is bumped and the new wire is added to
//! `WIRES` as that version's entry. Entries are never edited: an old version keeps its wire.
//! Result shapes of individual commands are not covered (they are not envelope).

use ba_protocol::{
    ErrorBody, ErrorCode, PROTOCOL_VERSION, ProgressEvent, Request, Response, keepalive,
};
use serde_json::{Value, json};

const WIRES: &[(u32, &str)] = &[
    (
        3,
        "codes: AUTH_ERROR PARSE_ERROR UNKNOWN_COMMAND VALIDATION_ERROR NOT_FOUND INVALID_STATE DRIVER_UNSAFE BLENDER_ERROR JOB_CANCELLED SESSION_STOPPING TIMEOUT SCRIPT_ERROR INTERNAL_ERROR\n\
     keepalive: {\"keepalive\":true}\n\
     request: cmd gpu_admitted id params protocol token\n\
     response: build error id ms ok result\n\
     error: code details fix_hint message\n\
     progress: frame frames_done job_id progress stage total_frames",
    ),
    (
        4,
        "codes: AUTH_ERROR PARSE_ERROR UNKNOWN_COMMAND VALIDATION_ERROR NOT_FOUND INVALID_STATE DRIVER_UNSAFE BLENDER_ERROR JOB_CANCELLED SESSION_STOPPING TIMEOUT SCRIPT_ERROR INTERNAL_ERROR\n\
         keepalive: {\"keepalive\":true}\n\
         request: cmd id params protocol token\n\
         response: build error id ms ok result\n\
         error: code details fix_hint message\n\
         progress: frame frames_done job_id progress stage total_frames",
    ),
];

fn keys(value: Value) -> String {
    value
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect::<Vec<_>>()
        .join(" ")
}

fn wire() -> String {
    let codes: Vec<&str> = ErrorCode::ALL.iter().map(|code| code.as_str()).collect();
    let error = ErrorBody {
        code: ErrorCode::InternalError,
        message: "m".into(),
        fix_hint: Some("h".into()),
        details: Some(json!({})),
    };
    let request = Request::new("c", json!({})).with_id("i").with_token("t");
    let response = Response::ok(Some("i".into()), json!({}), 1.0).with_build("b");
    let mut response = serde_json::to_value(response).unwrap();
    response["error"] = serde_json::to_value(&error).unwrap();
    let progress = ProgressEvent {
        job_id: "j".into(),
        frame: 1,
        frames_done: 1,
        total_frames: 1,
        progress: 1.0,
        stage: "s".into(),
    };
    format!(
        "codes: {}\nkeepalive: {}\nrequest: {}\nresponse: {}\nerror: {}\nprogress: {}",
        codes.join(" "),
        keepalive(),
        keys(serde_json::to_value(request).unwrap()),
        keys(response),
        keys(serde_json::to_value(error).unwrap()),
        keys(serde_json::to_value(progress).unwrap()),
    )
}

#[test]
fn the_wire_changes_only_with_the_protocol_version() {
    let versions: Vec<u32> = WIRES.iter().map(|(version, _)| *version).collect();
    assert!(
        versions.windows(2).all(|w| w[0] < w[1]),
        "one entry per version: {versions:?}"
    );
    let known = WIRES
        .iter()
        .find(|(version, _)| *version == PROTOCOL_VERSION);
    let now = wire();
    match known {
        Some((_, wire)) => assert_eq!(
            now, *wire,
            "the wire changed under protocol {PROTOCOL_VERSION}: bump PROTOCOL_VERSION and add this wire as its entry"
        ),
        None => panic!("protocol {PROTOCOL_VERSION} has no WIRES entry; add:\n{now}"),
    }
    // Every request carries the version.
    assert_eq!(
        serde_json::to_value(Request::new("c", json!({}))).unwrap()["protocol"],
        PROTOCOL_VERSION
    );
}
