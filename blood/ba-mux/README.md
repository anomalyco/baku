# ba.mux

> [!WARNING]
> **Blood `blood/ba-mux` is early pre-alpha and unaudited. Do not use it in production.** APIs will change.

Clean-room stream multiplexing, explicit relay routing and BLAKE3/Bao verified content-addressed
storage in pure Blood (`caps: []`, no FFI, zero `unsafe`). Every file in the package shares the
types and single `ba.mux.Error` in `types.blood`.

## Stream multiplexing

`session.blood` and `frame.blood` implement a yamux-style binary protocol with a fixed 12-byte
big-endian header:

| Field | Size | Meaning |
| --- | ---: | --- |
| `version` | 1 | `PROTOCOL_VERSION` (`1`) |
| `kind` | 1 | `Open`, `Data`, `WindowUpdate`, `Finish`, `Reset`, `Ping`, `Pong`, `GoAway` |
| `flags` | 2 | reserved, must be zero |
| `stream_id` | 4 | stream ID, or 32-bit nonce on `Ping`/`Pong` |
| `length` | 4 | `Data` payload bytes, window delta, status code, or zero |

`length` is metadata for non-`Data` frames. Clients open odd stream IDs (1, 3, 5, ...) and servers
open even IDs (2, 4, 6, ...). A session enforces the peer parity, monotonic peer stream IDs,
`max_frame_size`, `max_concurrent_streams`, and per-stream flow-control windows
(`initial_window` through `max_window`). Both peers must use identical window settings.

- `Open` creates a bidirectional stream; the peer receives `Event.StreamOpened`.
- `Data` carries up to `max_frame_size` bytes and consumes send/receive window credit.
- `WindowUpdate` adds credit; `Session.grant_window` queues it.
- `Finish` half-closes the sender's write side; the peer receives `Event.StreamFinished`.
- `Reset` aborts both directions and carries a 32-bit status code.
- `Ping`/`Pong` echo a 32-bit nonce; `Session.ping` queues a ping and incoming pings are
  answered automatically with a pong.
- `GoAway` stops new streams; `Session.close` queues it with the last accepted peer stream ID.

`Session` is incremental and sans-I/O: `feed(bytes)` consumes arbitrary chunks and buffers
partial frames, `poll_event()` drains owned `Event` values, and `take_outgoing()` returns encoded
wire bytes. `open_stream`, `send` (returns bytes accepted within the current window),
`finish_stream`, `reset_stream`, `grant_window`, and `ping` queue frames.

## Explicit relay

`relay.blood` defines the relay wire protocol and a bounded `RelayRouter`. Messages are framed by
an 8-byte header (`version`, `kind`, reserved `flags`, body `length`) followed by the body:

| Message | Body |
| --- | --- |
| `Register` | 32-byte `peer_id` |
| `Forward` | 32-byte `dst` and payload |
| `Deliver` | 32-byte `src` and payload |
| `PeerGone` | 32-byte `peer_id` |
| `Ping`/`Pong` | 32-bit nonce |

The router validates authenticated sender identity, rejects spoofed `Register`/`PeerGone`/`Deliver`
frames, always fills `Deliver.src` from the authenticated sender (a `Forward` has no `src` field),
bounds payloads by `max_frame_size`, and bounds each peer's queued `Deliver` messages by
`max_queue_frames`.

## BLAKE3/Bao verified storage

`bao.blood` implements the BLAKE3 verified-streaming (Bao) format with 1,024-byte chunks and
32-byte parent chaining values:

- The 8-byte little-endian content length is followed by parent nodes and chunks in pre-order.
- A parent node is the concatenated left and right child chaining values (64 bytes).
- Combined encodings inline chunks; outboard encodings omit chunks and are read alongside the
  content.
- Slices contain the length header, the parent nodes on paths to the selected chunks, and the
  selected chunks inline for an arbitrary `(offset, len)` range.
- The root digest is identical to `std.hash.blake3`; full, incremental chunk-by-chunk, and slice
  decoding verify every node before exposing bytes.

`cas.blood` provides the pure in-memory `MemoryStore` and the blob-fetch request/response wire
codec: `put`, `verify_and_put`, `get`, `contains`, `remove`, `outboard`, `extract_slice`, and
`response`. Content is addressed by its 32-byte BLAKE3 `Digest`.

## Verification

```sh
cd blood/ba-mux
blood check .
blood test --release .
blood lint .
```
