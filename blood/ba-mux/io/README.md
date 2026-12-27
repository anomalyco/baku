# ba.mux.io

> [!WARNING]
> **Blood `ba.mux.io` is early pre-alpha and unaudited. Do not use it in production.** APIs will change.

`ba.mux.io` connects the pure sans-I/O `ba.mux` package to real non-blocking transports and files. It
depends only on `ba.mux`, `tls`, and `tls.io`, and uses granular `std.sys.Net` and `std.sys.Fs`
services (no FFI, zero `unsafe`).

## Connections

`conn.blood` provides two drivers that own a `ba.mux.Session` plus its transport:

- `TlsConn` drives the session over an established `tls.io.Stream` (TLS 1.3).
- `TcpConn` drives the session over a non-blocking `std.os.Fd`.

Both expose `new`, `borrow_fd`, `role`, `open_stream`, `send`, `finish_stream`, `reset_stream`,
`grant_window`, `ping`, `poll_event`, `drive`, `is_closed`, `is_failed`, and `close`. `drive`
flushes encoded `take_outgoing` bytes, reads incoming transport bytes into `Session.feed`, and
returns `ConnFlow.Progress`, `ConnFlow.Blocked`, `ConnFlow.Ended`, or `ConnFlow.Failed`.

`relay_pump` is a loopback relay helper: it decodes one or more relay frames received from a peer,
feeds them into a `ba.mux.RelayRouter`, and returns each destination peer's encoded outbound batches
so a test or server loop can forward them over its connections.

## Filesystem store

`FsStore` stores verified blobs under a root directory using hex content addresses and
`std.sys.Fs.write_atomic` for atomic replacement after hash verification. It offers the same
`put`, `verify_and_put`, `get`, `contains`, `remove`, `outboard`, `extract_slice`, and
`response` operations as `ba.mux.MemoryStore`, with `ba.mux.io.Error` carrying I/O, TLS, and ba.mux
failures.

## Verification

```sh
cd blood/ba-mux
blood test --release io
blood lint io
```

The daemon-free loopback tests bind `127.0.0.1:0`, complete a real TLS 1.3 handshake, multiplex
concurrent bidirectional streams, transfer a multi-chunk Bao-verified blob, and relay between two
peers.
