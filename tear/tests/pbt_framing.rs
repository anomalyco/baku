//! P-FR: length-prefixed JSON framing and the wire envelopes (ba-protocol::framing,
//! ba-protocol::messages, ba-protocol::error).
//!
//! Independent reference rules (from the framing module docs and tear/PROPERTIES.md):
//! - A frame is a 4-byte big-endian u32 payload length followed by exactly that many bytes of
//!   UTF-8 JSON. LENGTH_PREFIX_BYTES is 4 and the payload cap is 32 MiB.
//! - read_frame returns None only for a clean EOF on a frame boundary. A cut anywhere inside
//!   the prefix or the payload is UnexpectedEof.
//! - A declared length of 0 is InvalidData. A declared length above the limit is InvalidData
//!   and must be rejected from the prefix alone: no body read, no allocation for it.
//! - write_frame_with_limit rejects a payload larger than the limit with InvalidInput and
//!   writes nothing; a payload of exactly the limit is accepted, as is a declared length of
//!   exactly the limit on read.
//! - A body that is not UTF-8 JSON, is not JSON at all, or is JSON of the wrong shape for the
//!   target type is InvalidData, never a panic.
//! - ErrorCode's serde string equals its documented as_str wire form, round-trips, and every
//!   code has a non-empty fix hint.

use ba_protocol::{
    ErrorBody, ErrorCode, MAX_FRAME_BYTES, ProgressEvent, Request, Response, encode_frame,
    read_frame, read_frame_with_limit, write_frame, write_frame_with_limit,
};
use serde_json::{Map, Value, json};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::{self, Cursor, Read};
use tear_pbt::prelude::*;

// ---------------------------------------------------------------------------
// Allocation probe: the largest single allocation this thread made inside a closure
// ---------------------------------------------------------------------------

struct PeakAlloc;

thread_local! {
    static PEAK: Cell<usize> = const { Cell::new(0) };
}

fn note_alloc(size: usize) {
    // try_with: allocations during thread teardown must not panic.
    let _ = PEAK.try_with(|peak| {
        if size > peak.get() {
            peak.set(size);
        }
    });
}

unsafe impl GlobalAlloc for PeakAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: PeakAlloc = PeakAlloc;

/// Run `f` and return its result with the largest single allocation it made on this thread.
fn peak_alloc_during<R>(f: impl FnOnce() -> R) -> (R, usize) {
    PEAK.with(|peak| peak.set(0));
    let result = f();
    (result, PEAK.with(Cell::get))
}

// ---------------------------------------------------------------------------
// JSON value generator
// ---------------------------------------------------------------------------

fn json_number() -> Gen<Value> {
    r#gen::frequency([
        (
            4,
            r#gen::i64_range(-1_000_000..=1_000_000).map(|n| json!(n)),
        ),
        (2, r#gen::u64_range(0..=u64::MAX).map(|n| json!(n))),
        (2, r#gen::f64_range(-1e60..=1e60).map(|f| json!(f))),
        (
            1,
            r#gen::constant_from(vec![
                json!(i64::MIN),
                json!(i64::MAX),
                json!(u64::MAX),
                json!(0.0),
                json!(-0.0),
                json!(1e-300),
                json!(1.797_693_134_862_315_7e308),
            ]),
        ),
    ])
}

fn json_string() -> Gen<String> {
    r#gen::frequency([
        (4, r#gen::string().max_len(32)),
        (
            2,
            r#gen::string().charset(Charset::AsciiPrintable).max_len(16),
        ),
        (
            1,
            r#gen::constant_from(
                [
                    "",
                    "\"",
                    "\\",
                    "\n",
                    "\t",
                    "\u{0}",
                    "\u{1f}",
                    "\u{7f}",
                    "é",
                    "日本語",
                    "😀",
                    "a\u{2028}b",
                ]
                .iter()
                .map(|s| (*s).to_string())
                .collect::<Vec<_>>(),
            ),
        ),
    ])
}

fn json_leaf() -> Gen<Value> {
    r#gen::frequency([
        (3, json_number()),
        (3, json_string().map(Value::String)),
        (2, r#gen::bool().map(Value::Bool)),
        (1, r#gen::constant(Value::Null)),
    ])
}

fn json_key() -> Gen<String> {
    r#gen::frequency([
        (4, r#gen::string().max_len(12)),
        (1, r#gen::constant(String::new())),
    ])
}

fn json_value() -> Gen<Value> {
    r#gen::recursive_with_depth(json_leaf(), 4, |inner| {
        r#gen::frequency([
            (3, r#gen::vec(inner.clone(), 0..=4).map(Value::Array)),
            (
                2,
                r#gen::vec(r#gen::tuple((json_key(), inner)), 0..=4).map(|pairs| {
                    let mut map = Map::new();
                    for (key, value) in pairs {
                        map.insert(key, value);
                    }
                    Value::Object(map)
                }),
            ),
        ])
    })
}

/// JSON that is not `null`, for Option<Value> wire fields where JSON null means None.
fn non_null_json() -> Gen<Value> {
    json_value().filter(|value| !value.is_null())
}

fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

// ---------------------------------------------------------------------------
// P-FR-1: read_frame(encode_frame(v)) == Some(v)
// ---------------------------------------------------------------------------

#[tear_pbt::test]
fn p_fr_1_encode_decode_roundtrip() {
    property(json_value(), |cx, value| {
        cx.collect(json_kind(&value));
        let payload = serde_json::to_vec(&value).expect("serialize a JSON value");
        let encoded = encode_frame(&value).expect("encode a JSON value");

        // Reference framing: 4-byte big-endian length, then exactly that many payload bytes.
        prop_assert_eq!(encoded.len(), 4 + payload.len());
        let declared = u32::from_be_bytes(encoded[..4].try_into().expect("4-byte prefix")) as usize;
        prop_assert_eq!(declared, payload.len());
        prop_assert_eq!(&encoded[4..], payload.as_slice());

        let mut cursor = Cursor::new(encoded);
        let got: Option<Value> = read_frame(&mut cursor).expect("read the frame just written");
        prop_assert_eq!(&got, &Some(value));
        prop_assert_eq!(cursor.position() as usize, 4 + payload.len());
    })
    .check();
}

// ---------------------------------------------------------------------------
// P-FR-2: N concatenated frames read back as the N values, then None
// ---------------------------------------------------------------------------

#[tear_pbt::test]
fn p_fr_2_concatenated_frames() {
    property(r#gen::vec(json_value(), 0..=6), |cx, values| {
        cx.collect(format!("{} frames", values.len()));
        let mut stream = Vec::new();
        for value in &values {
            write_frame_with_limit(&mut stream, value, MAX_FRAME_BYTES)
                .expect("write a frame under the cap");
        }

        let mut cursor = Cursor::new(stream);
        for (index, expected) in values.iter().enumerate() {
            let got: Option<Value> = read_frame(&mut cursor)
                .unwrap_or_else(|e| panic!("frame {index} should read cleanly: {e}"));
            prop_assert_eq!(&got, &Some(expected.clone()));
        }
        let eof: Option<Value> = read_frame(&mut cursor).expect("clean EOF after the last frame");
        prop_assert!(eof.is_none());
    })
    .check();
}

// ---------------------------------------------------------------------------
// P-FR-3: every cut inside a frame is UnexpectedEof; a cut between frames is None
// ---------------------------------------------------------------------------

fn read_stream(bytes: &[u8]) -> (Vec<Value>, Option<io::ErrorKind>) {
    let mut cursor = Cursor::new(bytes);
    let mut values = Vec::new();
    loop {
        match read_frame::<_, Value>(&mut cursor) {
            Ok(Some(value)) => values.push(value),
            Ok(None) => return (values, None),
            Err(e) => return (values, Some(e.kind())),
        }
    }
}

#[tear_pbt::test]
fn p_fr_3_stream_cuts() {
    property(r#gen::vec(json_value(), 0..=4), |cx, values| {
        cx.collect(format!("{} frames", values.len()));
        let mut stream = Vec::new();
        let mut boundaries = vec![0usize];
        for value in &values {
            stream.extend_from_slice(&encode_frame(value).expect("encode a frame"));
            boundaries.push(stream.len());
        }

        for cut in 0..=stream.len() {
            let complete = boundaries[1..].iter().filter(|&&b| b <= cut).count();
            let (got, error) = read_stream(&stream[..cut]);
            if boundaries.contains(&cut) {
                prop_assert!(
                    error.is_none(),
                    "cut at frame boundary {cut}/{} must be a clean EOF, got {error:?}",
                    stream.len()
                );
                prop_assert_eq!(&got[..], &values[..complete]);
            } else {
                prop_assert!(
                    error == Some(io::ErrorKind::UnexpectedEof),
                    "cut inside a frame at {cut}/{} must be UnexpectedEof",
                    stream.len()
                );
                prop_assert_eq!(&got[..], &values[..complete]);
            }
        }
    })
    .check();
}

// ---------------------------------------------------------------------------
// P-FR-4: limits (with small limits, plus the 32 MiB header-only check)
// ---------------------------------------------------------------------------

/// A reader that supplies exactly one 4-byte length prefix and treats any further read as a
/// failure. It proves the over-limit prefix is rejected from the prefix alone.
struct PrefixOnly {
    prefix: [u8; 4],
    served: bool,
}

impl Read for PrefixOnly {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.served {
            return Err(io::Error::other(
                "read_frame asked for a body after an over-limit prefix",
            ));
        }
        self.served = true;
        let n = buf.len().min(4);
        buf[..n].copy_from_slice(&self.prefix[..n]);
        Ok(n)
    }
}

/// Build a raw frame whose declared length is the payload length.
fn raw_frame(payload: &[u8]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(4 + payload.len());
    frame.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    frame.extend_from_slice(payload);
    frame
}

#[tear_pbt::test]
fn p_fr_4_limits() {
    // Reference constants from the framing docs.
    prop_assert_eq!(MAX_FRAME_BYTES, 32 * 1024 * 1024);
    prop_assert_eq!(ba_protocol::LENGTH_PREFIX_BYTES, 4);

    property(r#gen::usize_range(8..=256), |cx, limit| {
        cx.collect(if limit % 2 == 0 {
            "even limit"
        } else {
            "odd limit"
        });

        // A JSON string of limit-2 ASCII characters serializes to exactly limit bytes.
        let at_limit = Value::String("a".repeat(limit - 2));
        let payload = serde_json::to_vec(&at_limit).expect("serialize");
        prop_assert_eq!(payload.len(), limit);

        // Exactly the limit is accepted on write, with the correct prefix and payload.
        let mut written = Vec::new();
        write_frame_with_limit(&mut written, &at_limit, limit)
            .expect("a payload of exactly the limit is accepted");
        prop_assert_eq!(written.len(), 4 + limit);
        prop_assert_eq!(
            u32::from_be_bytes(written[..4].try_into().expect("4-byte prefix")) as usize,
            limit
        );
        prop_assert_eq!(&written[4..], payload.as_slice());

        // Exactly the limit is accepted on read.
        let mut reader = Cursor::new(written.clone());
        let got: Option<Value> =
            read_frame_with_limit(&mut reader, limit).expect("read a payload of exactly the limit");
        prop_assert_eq!(&got, &Some(at_limit.clone()));

        // One byte over the limit is rejected on write and nothing is written.
        let over_limit = Value::String("a".repeat(limit - 1));
        let over_payload = serde_json::to_vec(&over_limit).expect("serialize");
        prop_assert_eq!(over_payload.len(), limit + 1);
        let mut untouched = Vec::new();
        let err = write_frame_with_limit(&mut untouched, &over_limit, limit)
            .expect_err("a payload of limit+1 is rejected on write");
        prop_assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        prop_assert!(
            untouched.is_empty(),
            "a rejected write must not touch the stream"
        );

        // One byte over the limit is rejected on read, even though the body is present.
        let over_frame = raw_frame(&over_payload);
        let mut reader = Cursor::new(over_frame);
        let err = read_frame_with_limit::<_, Value>(&mut reader, limit)
            .expect_err("a declared length of limit+1 is rejected on read");
        prop_assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // Exactly the limit is rejected by a reader whose limit is one smaller.
        let mut reader = Cursor::new(written);
        let err = read_frame_with_limit::<_, Value>(&mut reader, limit - 1)
            .expect_err("a declared length of limit is rejected by a limit-1 reader");
        prop_assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // Any declared length above the limit is rejected from the prefix alone: no further
        // read, and no allocation anywhere near the declared size.
        let declared = (limit + 1).max(limit.saturating_mul(1 << 16));
        let mut prefix_only = PrefixOnly {
            prefix: (declared as u32).to_be_bytes(),
            served: false,
        };
        let (result, peak) =
            peak_alloc_during(|| read_frame_with_limit::<_, Value>(&mut prefix_only, limit));
        let err = result.expect_err("an over-limit prefix is rejected");
        prop_assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        prop_assert!(
            peak < declared,
            "rejecting a {declared}-byte prefix allocated {peak} bytes"
        );
    })
    .check();
}

/// The real cap: a header claiming MAX_FRAME_BYTES + 1 with no body behind it is rejected from
/// the prefix, without reading further and without allocating the claimed body.
#[test]
fn p_fr_4_max_plus_one_prefix_rejected_without_body() {
    let mut prefix_only = PrefixOnly {
        prefix: ((MAX_FRAME_BYTES + 1) as u32).to_be_bytes(),
        served: false,
    };
    let (result, peak) = peak_alloc_during(|| read_frame::<_, Value>(&mut prefix_only));
    let err = result.expect_err("MAX+1 declared bytes is rejected from the prefix");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
    assert!(prefix_only.served);
    assert!(
        peak < 1024 * 1024,
        "rejecting a MAX+1 prefix allocated {peak} bytes"
    );
}

/// The real cap on both sides: exactly MAX_FRAME_BYTES of payload is accepted by write_frame,
/// encode_frame and read_frame; MAX_FRAME_BYTES + 1 is refused by all three.
#[test]
fn p_fr_4_max_frame_bytes_boundary() {
    let at_max = Value::String("a".repeat(MAX_FRAME_BYTES - 2));
    let mut written = Vec::new();
    write_frame(&mut written, &at_max).expect("exactly MAX_FRAME_BYTES is accepted on write");
    assert_eq!(written.len(), 4 + MAX_FRAME_BYTES);
    assert_eq!(
        u32::from_be_bytes(written[..4].try_into().expect("4-byte prefix")) as usize,
        MAX_FRAME_BYTES
    );
    let encoded = encode_frame(&at_max).expect("exactly MAX_FRAME_BYTES is accepted by encode");
    assert!(
        encoded == written,
        "encode_frame and write_frame disagree at the cap"
    );
    let got: Option<Value> = read_frame(&mut Cursor::new(&written))
        .expect("exactly MAX_FRAME_BYTES is accepted on read");
    assert!(
        got.as_ref() == Some(&at_max),
        "the frame at the cap did not round-trip"
    );
    drop((got, encoded, at_max));

    let over = Value::String("a".repeat(MAX_FRAME_BYTES - 1));
    let mut untouched = Vec::new();
    let err = write_frame(&mut untouched, &over).expect_err("MAX+1 is refused on write");
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "{err}");
    assert!(
        untouched.is_empty(),
        "a refused write must not touch the stream"
    );
    let err = encode_frame(&over).expect_err("MAX+1 is refused by encode");
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "{err}");

    // Reuse the written frame with the prefix bumped by one and one more body byte.
    written[..4].copy_from_slice(&((MAX_FRAME_BYTES + 1) as u32).to_be_bytes());
    written.push(b' ');
    let err = read_frame::<_, Value>(&mut Cursor::new(&written))
        .expect_err("a declared MAX+1 is refused on read");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
}

// ---------------------------------------------------------------------------
// P-FR-5: garbage bodies are InvalidData, never a panic
// ---------------------------------------------------------------------------

/// How one garbage body was made, for the collect table.
#[derive(Clone, Debug)]
enum Garbage {
    /// Arbitrary bytes (mostly not UTF-8).
    Bytes(Vec<u8>),
    /// Arbitrary printable text (mostly not JSON).
    Text(String),
    /// A serialized Request with one byte flipped, inserted or deleted, or cut short.
    Mutated(Vec<u8>, BodyMutation),
    /// Valid JSON of some other shape.
    OtherJson(Value),
    /// Hand-picked wrong shapes for Request.
    Fixed(Vec<u8>),
}

#[derive(Clone, Debug)]
enum BodyMutation {
    Flip(usize, u8),
    Insert(usize, u8),
    Delete(usize),
    Truncate(usize),
}

fn garbage_gen() -> Gen<Garbage> {
    let fixed = vec![
        b"null".to_vec(),
        b"true ".to_vec(),
        b"[1,2,3]".to_vec(),
        b"\"just a string\"".to_vec(),
        b"{}".to_vec(),
        b"{\"cmd\":42}".to_vec(),
        b"{\"cmd\":null}".to_vec(),
        b"{\"cmd\":\"session.ping\",\"id\":7}".to_vec(),
        b"{\"cmd\":\"x\",\"token\":[]}".to_vec(),
        b"{\"cmd\":\"x\",\"cmd\":\"y\"}".to_vec(),
        b"{\"job_id\":\"x\"}".to_vec(),
        b"{\"cmd\":\"x\",\"params\":}".to_vec(),
        b"{\"cmd\":\"x\"".to_vec(),
        b"{\"cmd\":\"\xff\"}".to_vec(),
        b"{not json}".to_vec(),
        b"hello".to_vec(),
        b"\xef\xbb\xbf{\"cmd\":\"x\"}".to_vec(),
    ];
    let mutation = r#gen::tuple((
        r#gen::u8_range(0..=3),
        r#gen::usize_range(0..=usize::MAX),
        r#gen::u8_range(0..=u8::MAX),
    ));
    r#gen::one_of([
        r#gen::bytes_len(1..=48).map(Garbage::Bytes),
        r#gen::string()
            .charset(Charset::AsciiPrintable)
            .min_len(1)
            .max_len(48)
            .map(Garbage::Text),
        r#gen::tuple((request_gen(), mutation)).map(|(request, (kind, at, byte))| {
            let body = serde_json::to_vec(&request).expect("serialize Request");
            let at = at % body.len();
            let mutation = match kind {
                0 => BodyMutation::Flip(at, byte.max(1)),
                1 => BodyMutation::Insert(at, byte),
                2 => BodyMutation::Delete(at),
                _ => BodyMutation::Truncate(at),
            };
            Garbage::Mutated(body, mutation)
        }),
        non_null_json().map(Garbage::OtherJson),
        r#gen::constant_from(fixed).map(Garbage::Fixed),
    ])
}

fn garbage_bytes(garbage: &Garbage) -> Vec<u8> {
    match garbage {
        Garbage::Bytes(bytes) | Garbage::Fixed(bytes) => bytes.clone(),
        Garbage::Text(text) => text.as_bytes().to_vec(),
        Garbage::OtherJson(value) => serde_json::to_vec(value).expect("serialize JSON"),
        Garbage::Mutated(body, mutation) => {
            let mut out = body.clone();
            match *mutation {
                BodyMutation::Flip(at, mask) => out[at] ^= mask,
                BodyMutation::Insert(at, byte) => out.insert(at, byte),
                BodyMutation::Delete(at) => {
                    out.remove(at);
                }
                BodyMutation::Truncate(at) => out.truncate(at),
            }
            out
        }
    }
}

fn garbage_kind(garbage: &Garbage) -> &'static str {
    match garbage {
        Garbage::Bytes(_) => "random bytes",
        Garbage::Text(_) => "random text",
        Garbage::Mutated(_, _) => "mutated request",
        Garbage::OtherJson(_) => "other json",
        Garbage::Fixed(_) => "fixed",
    }
}

/// True when a JSON object has the same key twice at its top level. serde's derived
/// Deserialize rejects a duplicate field, while serde_json::Value keeps the last one.
fn has_duplicate_top_level_key(body: &[u8]) -> bool {
    struct Keys(bool);
    impl<'de> serde::de::Visitor<'de> for Keys {
        type Value = bool;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("any JSON")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<bool, A::Error> {
            let mut seen = std::collections::BTreeSet::new();
            let mut dup = self.0;
            while let Some(key) = map.next_key::<String>()? {
                dup |= !seen.insert(key);
                map.next_value::<serde::de::IgnoredAny>()?;
            }
            Ok(dup)
        }
    }
    let mut de = serde_json::Deserializer::from_slice(body);
    serde::Deserializer::deserialize_map(&mut de, Keys(false)).unwrap_or(false)
}

/// The independent rule for a Request body (messages.rs, wire.rs): UTF-8 JSON
/// holding one object whose "cmd" is a string, whose "id" and "token" are absent, null or a
/// string, with "params" any JSON (default null) and other keys ignored. Returns the expected
/// (id, cmd, params, token), or None when the body must be refused.
#[allow(clippy::type_complexity)]
fn reference_request(body: &[u8]) -> Option<(Option<String>, String, Value, Option<String>)> {
    std::str::from_utf8(body).ok()?;
    if has_duplicate_top_level_key(body) {
        return None;
    }
    let Value::Object(map) = serde_json::from_slice::<Value>(body).ok()? else {
        return None;
    };
    let optional_string = |key: &str| -> Option<Option<String>> {
        match map.get(key) {
            None | Some(Value::Null) => Some(None),
            Some(Value::String(text)) => Some(Some(text.clone())),
            Some(_) => None,
        }
    };
    let cmd = match map.get("cmd")? {
        Value::String(cmd) => cmd.clone(),
        _ => return None,
    };
    let id = optional_string("id")?;
    let token = optional_string("token")?;
    let params = map.get("params").cloned().unwrap_or(Value::Null);
    Some((id, cmd, params, token))
}

#[tear_pbt::test]
fn p_fr_5_garbage_bodies_are_invalid_data() {
    property(garbage_gen(), |cx, garbage| {
        let body = garbage_bytes(&garbage);
        let expected = reference_request(&body);
        cx.collect(garbage_kind(&garbage));
        cx.collect_in(
            "outcome",
            if expected.is_some() {
                "still a valid request"
            } else {
                "refused"
            },
        );

        let mut reader = Cursor::new(raw_frame(&body));
        let result: io::Result<Option<Request>> = read_frame_with_limit(&mut reader, 4096);
        match (result, expected) {
            (Err(e), None) => prop_assert_eq!(e.kind(), io::ErrorKind::InvalidData),
            (Ok(Some(got)), Some((id, cmd, params, token))) => {
                prop_assert_eq!(&got.id, &id);
                prop_assert_eq!(&got.cmd, &cmd);
                prop_assert_eq!(&got.params, &params);
                prop_assert_eq!(&got.token, &token);
            }
            (Ok(got), None) => prop_assert!(
                false,
                "garbage body {:?} must be InvalidData, decoded {got:?}",
                String::from_utf8_lossy(&body)
            ),
            (Err(e), Some(_)) => prop_assert!(
                false,
                "body {:?} is a valid Request by the reference rule, got {e}",
                String::from_utf8_lossy(&body)
            ),
            (Ok(None), Some(_)) => prop_assert!(false, "a full frame read back as EOF"),
        }

        // The same body as a ProgressEvent, a stricter shape: refusals are InvalidData too.
        let mut reader = Cursor::new(raw_frame(&body));
        if let Err(e) = read_frame_with_limit::<_, ProgressEvent>(&mut reader, 4096) {
            prop_assert_eq!(e.kind(), io::ErrorKind::InvalidData);
        }
    })
    .example(Garbage::Fixed(b"{\"cmd\":\"x\",\"cmd\":\"y\"}".to_vec()))
    .example(Garbage::Fixed(b"{\"cmd\":\"\xff\"}".to_vec()))
    .check();
}

/// A declared length of 0 is invalid data, not a clean EOF.
#[test]
fn p_fr_5_zero_length_frame_is_invalid_data() {
    let err = read_frame_with_limit::<_, Request>(&mut Cursor::new(vec![0u8, 0, 0, 0]), 256)
        .expect_err("a zero declared length is invalid");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
}

// ---------------------------------------------------------------------------
// P-FR-6: envelope serde round-trips; every ErrorCode wire form and fix hint
// ---------------------------------------------------------------------------

fn error_body_gen() -> Gen<ErrorBody> {
    r#gen::tuple((
        r#gen::constant_from(ALL_ERROR_CODES.to_vec()),
        r#gen::string().max_len(32),
        r#gen::option(r#gen::string().max_len(32)),
        r#gen::option(non_null_json()),
    ))
    .map(|(code, message, fix_hint, details)| ErrorBody {
        code,
        message,
        fix_hint,
        details,
    })
}

fn request_gen() -> Gen<Request> {
    r#gen::tuple((
        r#gen::option(r#gen::string().max_len(16)),
        r#gen::string().max_len(24),
        json_value(),
        r#gen::option(r#gen::string().max_len(16)),
    ))
    .map(|(id, cmd, params, token)| Request {
        id,
        cmd,
        params,
        token,
        protocol: ba_protocol::PROTOCOL_VERSION,
        extensions: None,
    })
}

fn response_gen() -> Gen<Response> {
    r#gen::frequency([
        (
            1,
            r#gen::tuple((
                r#gen::option(r#gen::string().max_len(16)),
                non_null_json(),
                r#gen::f64_range(-1_000_000.0..=1_000_000.0),
            ))
            .map(|(id, result, ms)| Response::ok(id, result, ms)),
        ),
        (
            1,
            r#gen::tuple((
                r#gen::option(r#gen::string().max_len(16)),
                error_body_gen(),
                r#gen::f64_range(-1_000_000.0..=1_000_000.0),
            ))
            .map(|(id, error, ms)| Response::err(id, error, ms)),
        ),
    ])
}

fn progress_gen() -> Gen<ProgressEvent> {
    r#gen::tuple((
        r#gen::string().max_len(16),
        r#gen::i32_range(i32::MIN..=i32::MAX),
        r#gen::i32_range(i32::MIN..=i32::MAX),
        r#gen::i32_range(i32::MIN..=i32::MAX),
        r#gen::f64_range(-1_000_000.0..=1_000_000.0).map(|x| x as f32),
        r#gen::string().max_len(16),
    ))
    .map(
        |(job_id, frame, frames_done, total_frames, progress, stage)| ProgressEvent {
            job_id,
            frame,
            frames_done,
            total_frames,
            progress,
            stage,
        },
    )
}

fn request_roundtrip(request: &Request) {
    let encoded = serde_json::to_vec(request).expect("serialize Request");
    let decoded: Request = serde_json::from_slice(&encoded).expect("deserialize Request");
    assert_eq!(decoded.id, request.id, "Request id must survive");
    assert_eq!(decoded.cmd, request.cmd, "Request cmd must survive");
    assert_eq!(
        decoded.params, request.params,
        "Request params must survive"
    );
    assert_eq!(decoded.token, request.token, "Request token must survive");
}

fn response_roundtrip(response: &Response) {
    let encoded = serde_json::to_vec(response).expect("serialize Response");
    let decoded: Response = serde_json::from_slice(&encoded).expect("deserialize Response");
    assert_eq!(decoded.id, response.id, "Response id must survive");
    assert_eq!(decoded.ok, response.ok, "Response ok must survive");
    assert_eq!(decoded.ms, response.ms, "Response ms must survive");
    assert_eq!(
        decoded.result, response.result,
        "Response result must survive"
    );
    assert_eq!(decoded.error, response.error, "Response error must survive");
}

fn error_body_roundtrip(body: &ErrorBody) {
    let encoded = serde_json::to_vec(body).expect("serialize ErrorBody");
    let decoded: ErrorBody = serde_json::from_slice(&encoded).expect("deserialize ErrorBody");
    assert_eq!(&decoded, body, "ErrorBody must survive the round-trip");
}

fn progress_roundtrip(event: &ProgressEvent) {
    let encoded = serde_json::to_vec(event).expect("serialize ProgressEvent");
    let decoded: ProgressEvent =
        serde_json::from_slice(&encoded).expect("deserialize ProgressEvent");
    assert_eq!(&decoded, event, "ProgressEvent must survive the round-trip");
}

#[tear_pbt::test]
fn p_fr_6_envelope_roundtrips() {
    property(
        r#gen::tuple((
            request_gen(),
            response_gen(),
            progress_gen(),
            error_body_gen(),
        )),
        |cx, (request, response, progress, body)| {
            cx.collect(if response.is_ok() {
                "ok response"
            } else {
                "err response"
            });
            request_roundtrip(&request);
            response_roundtrip(&response);
            progress_roundtrip(&progress);
            error_body_roundtrip(&body);

            // The same envelopes travel inside frames.
            let frame = encode_frame(&request).expect("encode request frame");
            let got: Option<Request> =
                read_frame(&mut Cursor::new(frame)).expect("read request frame");
            let got = got.expect("one request");
            prop_assert_eq!(&got.id, &request.id);
            prop_assert_eq!(&got.cmd, &request.cmd);
            prop_assert_eq!(&got.params, &request.params);
            prop_assert_eq!(&got.token, &request.token);

            let frame = encode_frame(&response).expect("encode response frame");
            let decoded: Option<Response> =
                read_frame(&mut Cursor::new(frame)).expect("read response frame");
            let decoded = decoded.expect("one response");
            prop_assert_eq!(&decoded.id, &response.id);
            prop_assert_eq!(decoded.ok, response.ok);
            prop_assert_eq!(decoded.ms, response.ms);
            prop_assert_eq!(&decoded.result, &response.result);
            prop_assert_eq!(&decoded.error, &response.error);
        },
    )
    .check();
}

const ALL_ERROR_CODES: &[ErrorCode] = &[
    ErrorCode::AuthError,
    ErrorCode::ParseError,
    ErrorCode::UnknownCommand,
    ErrorCode::ValidationError,
    ErrorCode::NotFound,
    ErrorCode::InvalidState,
    ErrorCode::DriverUnsafe,
    ErrorCode::BlenderError,
    ErrorCode::JobCancelled,
    ErrorCode::SessionStopping,
    ErrorCode::SessionCapacity,
    ErrorCode::Timeout,
    ErrorCode::ScriptError,
    ErrorCode::InternalError,
];

/// Every variant, by an exhaustive match: a new ErrorCode variant stops this file compiling
/// until it is added to ALL_ERROR_CODES.
fn is_listed(code: ErrorCode) -> bool {
    match code {
        ErrorCode::AuthError
        | ErrorCode::ParseError
        | ErrorCode::UnknownCommand
        | ErrorCode::ValidationError
        | ErrorCode::NotFound
        | ErrorCode::InvalidState
        | ErrorCode::DriverUnsafe
        | ErrorCode::BlenderError
        | ErrorCode::JobCancelled
        | ErrorCode::SessionStopping
        | ErrorCode::SessionCapacity
        | ErrorCode::Timeout
        | ErrorCode::ScriptError
        | ErrorCode::InternalError => ALL_ERROR_CODES.contains(&code),
    }
}

#[tear_pbt::test]
fn p_fr_6_error_codes_roundtrip_and_have_hints() {
    // Wire forms are distinct, so a decoded code is never ambiguous.
    let wires: std::collections::BTreeSet<&str> =
        ALL_ERROR_CODES.iter().map(|code| code.as_str()).collect();
    assert_eq!(
        wires.len(),
        ALL_ERROR_CODES.len(),
        "ErrorCode wire forms collide"
    );

    property(
        r#gen::constant_from(ALL_ERROR_CODES.to_vec()),
        |cx, code| {
            cx.collect(code.as_str());
            prop_assert!(is_listed(code));
            // The documented wire form is the variant name in SCREAMING_SNAKE_CASE.
            let mut screaming = String::new();
            for (i, ch) in format!("{code:?}").chars().enumerate() {
                if ch.is_ascii_uppercase() && i > 0 {
                    screaming.push('_');
                }
                screaming.push(ch.to_ascii_uppercase());
            }
            prop_assert_eq!(code.as_str(), screaming.as_str());
            {
                let wire = serde_json::to_value(code).expect("serialize ErrorCode");
                prop_assert_eq!(&wire, &Value::String(code.as_str().to_string()));
                prop_assert!(!code.as_str().is_empty());
                prop_assert_eq!(code.to_string(), code.as_str());
                prop_assert!(
                    !code.fix_hint().trim().is_empty(),
                    "{} must have a non-empty fix hint",
                    code.as_str()
                );

                let decoded: ErrorCode =
                    serde_json::from_value(wire).expect("deserialize ErrorCode");
                prop_assert_eq!(decoded, code);

                let body = ErrorBody::new(code, "boom");
                prop_assert_eq!(body.effective_fix_hint(), code.fix_hint());
                prop_assert!(!body.effective_fix_hint().trim().is_empty());
                error_body_roundtrip(&body);

                let response = Response::err(Some("req-1".to_string()), body, 1.0);
                prop_assert_eq!(response.error_code(), Some(code));
                response_roundtrip(&response);
            }
        },
    )
    .check();
}
