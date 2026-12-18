# opencode_client

A native Blood 0.0.6 library for the OpenCode v2 HTTP API and server-sent
events. It has no application or window dependencies. Its direct
dependencies are `std`, `http`, `tls` and `tlsio`. Include these packages
and their dependencies in a Blood workspace, add `opencode_client` to `members`,
and add this dependency to a consumer:

```blood
Dep { name: "opencode_client", caps: [.Net, .Random, .Time], allow_ffi: true }
```

The calling program provides its system services and `http.DnsLookup`.
TLS uses pure Blood and requires no native AES provider. The test file illustrates the providers and full lifecycle.

## Servers

`discover()` reads `$XDG_STATE_HOME/opencode/service.json` or
`~/.local/state/opencode/service.json`; `discover_at(path)` reads a chosen
registration. The registration has `url` and optional `password`, `username`,
`token` or `bearer_token`. Discovery reads a registration; call `health()`
to check reachability.

```blood
let local = opencode_client.Client.new(opencode_client.discover()?)?
let info = local.health()?
let sessions = local.list_sessions("")?
```

Alternatively, construct `ServerConfig { url, username, password,
bearer_token, directory, timeout_ms, ca_file }`. Only `url` is required.
The username defaults to `opencode`; a nonempty bearer token takes
precedence over Basic authentication. Credentials go in headers. Redirects
are disabled. HTTPS uses TLS 1.3 with system trust anchors, or a PEM trust
bundle supplied in `ca_file`. The default request deadline is 15 seconds.
Use a hostname resolving to IPv4 or an IPv4 literal.

## Requests and streams

Methods return the decoded `std.json.Value` response, preserving the
server's `data` and `cursor` fields. Failures are `Error.Unreachable`,
`Unauthorized`, `NotFound`, `ProtocolError` and `Timeout`.

| Method | v2 endpoint |
| --- | --- |
| `health()` | `GET /api/info` |
| `list_sessions(directory)` | `GET /api/session` (up to 50 unarchived) |
| `get_session(id)` | `GET /api/session/:id` |
| `create_session(title, directory)` | `POST /api/session` |
| `list_messages(id)` | `GET /api/session/:id/message` (50 newest) |
| `send_message(id, text, context_parts)` | `POST /api/session/:id/prompt` |
| `abort_session(id)` | `POST /api/session/:id/interrupt` |
| `subscribe_events(last_id)` | `GET /api/event` |

Use `""` for an unspecified title, directory or event cursor; the default
directory is `ServerConfig.directory`, then the server location. Pass `[]`
for no context. Context strings are appended to the visible prompt text.

Subscribe **before** sending. `Events { session_id:id }` filters the global
event stream to one session. `stream.poll(mut events)` consumes the socket
owner and returns its successor with a `Read` result. Drain `events.pending`
and clear it between reads. Send once on `Connected`, append `Delta` text,
and reconcile it with the complete `TextEnd` value. `Tool` identifies
tool activity. `Idle`, `Failed` and `Interrupted` terminate a turn.
`Pending` means the socket would block. Call `close()` on the final owner
on every exit path. On transport loss, `client.reconnect(mut events,attempt)`
waits with capped exponential backoff and sends `Last-Event-ID` if available.
Bound retries at the caller and do not resubmit the prompt. Use message
history to reconcile a gap when a server does not replay missed events.

## Standalone tests

From the workspace root, point the paths below at this package. The Node.js
standard library and `openssl` supply the disposable loopback servers and test
CA. No public network or existing service is needed for the mock checks.

```sh
blood load .
node opencode_client/mock.mjs blood test opencode_client/client_tests.blood \
  --engine native --timeout 100 --show-output
```

Set `OC_TEST_LIVE=1` to also create one smoke session on the discovered
local service and check the streamed response. The mock checks exercise HTTP,
HTTPS, discovery, Basic and bearer authorization, all request methods, status
and deadline mapping, chunked UTF-8, session isolation and reconnection.
