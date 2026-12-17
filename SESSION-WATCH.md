# Read-only session RPC

A native client can list sessions, subscribe to evaluated geometry, or request
a GPU preview over a local stream socket. No CLI subprocess, MCP registration,
or link to the rendering engine is required. `ba` is one client:

```sh
ba session list --json
ba session list --peer studio
ba session watch shot --once --format json
ba session watch --peer studio shot --interval-ms 40 > shot.frames
ba session preview --peer studio shot --samples 4 --out shot.png
```

## Connect once per subscription

Use the normal Baku runtime root (`BAKU_RUNTIME_DIR`, otherwise `~/.baku`).
All sockets below use Baku's AF_UNIX stream transport, including Winsock
AF_UNIX on Windows. Read/write **exactly** the indicated lengths; a socket
read may split or combine frames.

* **Broker, local or remote:** connect to `farm/watch.sock` under that root
  and write the **32 raw bytes** from its sibling `watch.sock.cap` first.
  This owner-only capability is separate from administration. Read it again
  after a broker restart. For overlong socket paths, use
  `ba_supervisor::farm::watch_path`: `s/f<16 lowercase hex digits>.sock`,
  FNV-1a-64 of the runtime path bytes followed by NUL and ASCII `watch`
  (107-byte path limit on Linux/Windows, 103 elsewhere). Append `.cap` to
  the actual socket path. A running farm broker is required.
* **Direct session, farm optional:** read `sessions/<session>.json` under
  that root. Connect to `socket_path` and supply its `token` in the request.
  No capability prefix. Use this for a running local session. An observer
  never creates, resumes, or recovers a document.

Send **u32 big-endian JSON byte length**, then that many UTF-8 bytes, no
newline. Maximum broker request: 4096 bytes. One request per connection.
Keep the socket open for replies. Close to cancel. Examples:

```json
{"protocol":6,"cmd":"session.list","params":{}}
{"protocol":6,"cmd":"session.watch","params":{"peer":"studio","session":"shot","interval_ms":40}}
{"protocol":6,"cmd":"scene.snapshot","params":{"session":"shot"}}
{"protocol":6,"cmd":"scene.preview","params":{"peer":"studio","session":"shot","samples":4}}
{"protocol":6,"cmd":"session.watch","token":"<local session token>","params":{}}
```

Omit `peer` for local access. Direct session requests cannot specify a peer
and may omit the session name. `scene.snapshot` is `session.watch` with
`once:true`. Watch defaults: `once:false`, `interval_ms:100` (16–60000).
Preview samples: 1–16, default 4. No request accepts source code, filenames,
output paths, or arbitrary daemon commands on the read-only broker port.

## Read frames

Read a **u32 big-endian length**, then a UTF-8 JSON object (1 byte to 4 MiB),
then any binary data described below. Repeat for a continuing watch. Ignore
`{"idle":true}` heartbeats. A top-level `error` or premature EOF terminates
the request. Discard incomplete frames. Reconnect for a fresh snapshot.

* `session.list`: the local logical list shape, e.g.
  `{"sessions":["shot"],"entries":[{"session":"shot","state":"running","pid":12,"started_at":123.0}]}`.
  Only live sessions can stream. No binary data.
* `scene.preview`: `{"png_bytes":N}` then exactly N PNG bytes (max 4 MiB).
  This uses the isolated GPU renderer, the current frame and active camera,
  the scene engine and an in-memory 640×360 pixel readback. Cycles and EEVEE
  use the requested sample count. Workbench uses OFF for one sample, otherwise
  rounding up to 5, 8, 11 or 16 AA samples. Freestyle,
  compositor node trees and active sequencer strips are refused. The CLI's
  `--out` is interpreted only by the requesting machine.
* `session.watch` / `scene.snapshot`: the first header is a complete
  snapshot. Later headers are patches, in order, with monotonically increasing
  subscription-local `revision` starting at 1. Example empty scene:

```json
{"schema":"baku.scene-delta/1","revision":1,"frame":1,"blend_path":"","camera":null,"objects":[],"removed":[],"meshes":[]}
```

`camera` is null or `{name,lens_mm,aspect,location,matrix_world}`. An object
is `{name,visible,matrix_world,mesh_hash,material_rgba,poly_count}`. Matrices
are 16 column-major floats in Blender coordinates. Positions are object
local. The color is the active material's diffuse RGBA or the object color.
The stream includes evaluated mesh objects visible in the current view layer,
excluding hidden viewport/render objects and WIRE/BOUNDS display modes.

Names use Blender `name_full` to distinguish linked and local objects.
Apply `removed` names, then merge `objects` by name. Missing fields retain
their previous value, including unchanged camera, frame and blend path.
`camera:null` explicitly clears the camera. A transform-only change needs
just `name` and `matrix_world` in its object patch. No change means no delta.

`meshes` is an ordered array of `{mesh_hash,bytes}`. Read exactly `bytes`
raw bytes for each entry in order, **no extra prefix or padding**. Cache by
lowercase hex BLAKE3 of the entire payload. Even if all references disappear,
retain the hash for the connection's lifetime. A payload is sent only once
per subscriber. Max 64 MiB per mesh, 128 MiB total per snapshot, 65,536
distinct hashes per connection. Reconnect if the history budget is reached.

| Offset in bytes | Little-endian contents |
| --- | --- |
| 0 | `u32 V`, `u32 T` (vertex and triangle counts) |
| 8 | `f32[3*V]` positions, XYZ |
| `8+12*V` | `f32[3*V]` vertex normals, XYZ |
| `8+24*V` | `u32[3*T]` triangle vertex indices |
| `8+24*V+12*T` | `u8[T]` original polygon edge masks |

Validate `bytes == 8 + 24*V + 13*T` and indices `< V`. Bit i of mask t
marks triangle side `i → (i+1)%3` as an original boundary. Clear bits are
triangulation diagonals. The CLI defaults to these binary frames, omitting
heartbeats. `--format json` emits one JSON object per line with `base64`
added to each descriptor in place of trailing raw buffers.

## Pairing and scope

Both brokers must support `baku/session-watch/1`. Use `ba worker` pairing
as usual. Select an unambiguous public-key prefix, or add a name to
`~/.config/baku/farm-policy.json` before broker startup:
`{"peer_names":{"studio":"<full 64-hex-digit peer ID>"}}`.
Names and route hints never grant access. The existing farm network policy
controls direct routes, mDNS and relay use. The broker reuses its Ed25519
identity, verified iroh paths and trust table. No public listener is started
by an ordinary session daemon.

A worker can read only home sessions whose current generation it was granted.
A paired home can inspect sessions on its worker. Pair only machines trusted
with those scenes, including blend paths. Pending invitations, unknown keys
and revoked peers are denied. The QUIC stream carries only the closed
`{cmd,params}` query (without `peer`, protocol or local credentials), then
request FIN and the same reply frames. It cannot chain proxies. Authority is
checked at admission and during transfer. Socket backpressure and delta
comparison run off the actor; the actor services snapshots between writes
and jobs. Observation does not extend the session's idle lease.
