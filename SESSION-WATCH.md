# Session RPC

For the paired project chooser, timeline, frame and edit calls, see [Remote edit](REMOTE-EDIT.md).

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

## Binary sessions (`baku.bin-rpc/1`)

For a binary stream, use the same endpoint, capability and grants. In place
of the JSON request below, send `BKU1` once and a little-endian frame. QUIC
uses one bidirectional stream per request; finish the
send side after the request. All replies, including heartbeats and denials,
use the 12-byte binary envelope without another magic prefix. A binary stream
never falls back to JSON. JSON framing is local only.

See [the wire specification](crates/ba-ui-rpc/src/binary.rs) for opcodes,
field order, limits, dynamic values, string ids and section flags. For example,
a session list with request id 1 is `42 4b 55 31 01 00 00 00 01 00 00 00 00 00
00 00` after the local broker capability, or directly on an authenticated
QUIC stream. On a direct daemon connection set flag 1 and prepend the token
string to the body. Flag 2 routes a local broker request by peer; the broker
removes this field before forwarding. Remote peers cannot send either flag.
The broker still uses separate watch and control capabilities.

```rust
use ba_ui_rpc::binary::{self, Call, Frame, Response};
let call = Call::Snapshot { session: "shot".into() };
let mut stream = std::io::BufReader::new(binary::connect(root, peer, 7, &call)?);
loop {
    let frame = Frame::read(&mut stream, 7)?;
    if matches!(frame.response, Response::Heartbeat {}) { continue; }
    // Consume the typed response and raw buffers before closing this stream.
    break;
}
```

* Snapshot and watch share a delta layout. String ids are local to one
  frame. Apply optional sections only when present; an empty present list
  clears the previous list. A changed object may carry just its transform.
  `revision` is the actor's scene revision; `subscription` counts deltas.
* Playback indices are implicit in track order. Derive the aligned sections
  using `Pack::layout` and the same indexing as the JSON playback format below.
* Binary previews use four samples, 4–2048 pixels per side, ≤1,000,000 pixels
  total, and an optional camera name. Lint accepts only `include_static`,
  `top` (0–1000) and `rig`. Both are inspect operations.
* A session list is a projection of the logical inventory. Unavailable peer
  and path are empty strings, unavailable frame and dirty are zero. A remote
  session without a control grant or a non-running session is read-only.
* `cargo run --release -p ba-ui-rpc --example wire -- header.json` compares
  captured legacy metadata with the binary representation. Both byte counts
  include framing and mesh descriptors, excluding unchanged raw data.

## Legacy JSON requests (local sockets only)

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
just `name` and `matrix_world` in its object patch. Without an edit or a committed control request there is no delta.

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

Use `ba worker` pairing
as usual. Select an unambiguous public-key prefix, or add a name to
`~/.config/baku/farm-policy.json` before broker startup:
`{"peer_names":{"studio":"<full 64-hex-digit peer ID>"}}`.
Names and route hints never grant access. The existing farm network policy
controls direct routes, mDNS and relay use. The broker reuses its Ed25519
identity, verified iroh paths and trust table. No public listener is started
by an ordinary session daemon.

A worker can access only home sessions whose current generation it was granted.
A paired home can inspect sessions on its worker. Pair only machines trusted
with those scenes, including blend paths. Pending invitations, unknown keys
and revoked peers are denied. Each session stream carries one closed
BKU1 query without `peer` or local credentials, then request FIN and binary
replies. It cannot chain proxies. Authority is
checked at admission and during transfer. Socket backpressure and delta
comparison run off the actor; the actor services snapshots between writes
and jobs. Observation does not extend the session's idle lease.

### Multiplexed QUIC channels

On `baku/render/1` the worker opens the first bidirectional stream for
postcard Pair/Resume, Caps and all later ordered control frames. Credited
uni transfers retain their v1 headers and receipts. After Caps, a home with
the session service opens its first reverse bidi, sends the eight bytes
`BKM1BKU1` and FIN. The worker echoes those bytes and FIN to enable BKU1
streams in both directions. Missing or unsupported offers leave the farm
protocol intact. The session-only route (`baku/session-watch/1`) is pooled
when no negotiated render route exists. No request is replayed on failover.
Both brokers must support the relevant binary operations. Legacy local
clients use the [BKU1 metadata adapter](crates/ba-ui-rpc/src/binary/bridge.rs)
to preserve the full actor metadata and stream unmodified buffers.

| Class | QUIC priority | Concurrent per peer | Data |
| --- | ---: | ---: | --- |
| Control | 100 | 1 | Pair, heartbeat, lease, cancel, fences |
| Interactive | 80 | 8 | Session calls, edits, panel, watch deltas |
| Output | 40 | 4 | Returned images, previews |
| Bulk | 10 | 4 | Input, manifest, chunk table, playback pack |

Class comes from the validated operation or outstanding transfer credit.
Limits span both directions and both routes. Each connection permits 16 bidi
and 8 uni streams, with 2 MiB per-stream receive and 16 MiB connection
receive/send windows. The service admits at most 16 concurrent incoming RPCs
per peer and 64 globally, including incomplete requests. Excess RPCs are
rejected immediately. A credited render transfer waits for its class slot
within the same 30-second transfer deadline. A watch denial or truncated
payload resets only that stream on a shared render link. Revoking a peer
closes all registered routes and rejects late dials from the old pairing.

Priority orders ready writes; it cannot undo packets in flight, congestion
or connection-level flow control.

Reproduce the loopback measurement with
`cargo test -p ba-daemon --lib saturated_render_connection -- --ignored --nocapture`.
It times Ping/Pong and SessionList round trips from the worker while the
same home connection sends 64 MiB. The run fails unless both sets of 50
finish before the bulk write returns. Percentiles are nearest rank; throughput
uses decimal MB/s through the last byte read.

## Session edits and extension panels

`ba-ui-rpc` is the engine-independent Rust client. Use `connect(root, peer, &query)`
for streams and `call(root, peer, &query)` for the single responses below. Local
calls use the session token. For a paired destination the local proxy uses
`watch.sock` for reads and **`control.sock`** with its own `.cap` for writes
(the same short-path rules with `control` in place of `watch`). Only the
destination authorizes the authenticated peer. A watch capability cannot be
used to submit edits. The existing pairing and generation checks always apply.

Pairing grants **inspect**. To grant control, add `control_peers` to the
destination's `farm-policy.json` and restart its broker. Values are exact
full public IDs, never names or prefixes:

```json
{"control_peers":["<64 lowercase hex digits>"]}
```

Set `BAKU_SESSION_EXTENSIONS` to an absolute installed project directory **before
starting the session** or bind it in the user extensions config. This is
separate from a single caller's `--extensions` binding. No peer can supply a
project path. A direct client may use the normal local request `extensions`
field (`ba_ui_rpc::call_local` in Rust). Embedded defaults and explicit project pins follow the usual enable,
shadow, grant and integrity rules.

Each example is one typed query (add `protocol`, local `token` or proxy
`params.peer` as above). Replies have no binary payload. Skip `idle` frames;
a top-level `error` is terminal. An inspect peer attempting a write gets
`{"error":"PERMISSION_DENIED"}`.

```json
{"cmd":"ext.list","params":{"session":"shot"}}
{"cmd":"ext.panel","params":{"session":"shot","id":"example.layout","selection":["Cube"]}}
{"cmd":"ext.invoke","params":{"session":"shot","id":"example.layout","operation":"move","input":{"x":2}}}
{"cmd":"scene.set_frame","params":{"session":"shot","frame":24}}
```

* `ext.list` returns `{"extensions":[...]}` with `id`, `version`, `summary`,
  operation names in `operations` and optional `panel` metadata.
* `ext.panel` runs the pinned `state_op` with `{selection:[...]}` (empty by
  default), or `{}` for a strict global schema that excludes selection.
  The sandbox always rolls the scene back, including on success. Only the
  validated panel tree is returned.
* `ext.invoke` requires control. It runs a named, schema-checked operation
  through atomic `script.run`, returning `{"result":<operation output>}`.
  Panel controls can only reference declared actions; control clients can
  also invoke installed operations without panels.
* `scene.set_frame` requires control and evaluates the native scene directly,
  returning `{"frame":24}`. Both successful writes wake subscriptions immediately,
  even at long sampling intervals. Multiple edits before a sample can coalesce.

For playback, keep one `session.watch` stream open while sending
`scene.set_frame` controls. A seek receipt acknowledges evaluation; the
watch frame carries the latest sampled state. Treat omitted fields as
unchanged. Reconnecting starts a new mesh history and sends a full scene.

Across pure seeks the actor reuses rigid geometry and the outliner while
a subscriber holds the previous snapshot. It still samples visibility,
transforms, materials, cameras and potentially deforming geometry. Other
actor commands and jobs invalidate reuse, including edits that fail or
roll back. Successful panel reads preserve the cache only when the script
left the scene untouched. Deformation and evaluation can still dominate frame
time. Native fluid modifiers and imported keyed meshes are evaluated;
external render-only fluid proxies require a sequence import. Exit dyntopo
or multires sculpting before observing: those modes may have unflushed
geometry outside the evaluated mesh.

`scene.snapshot` and the first watch frame also contain `frame_start`,
`frame_end`, `fps` (render fps / fps_base), and `cameras`: each camera has
`name`, `matrix_world`, `lens_mm`, `sensor_width_mm`, `ortho_scale`, `is_ortho`,
`clip_start`, `clip_end`, `is_active`. `camera` retains its original shape.
`outliner` describes **all** scene objects with `name`, `object_type`, `parent`
(name or null) and `collections` (direct memberships). Those fields also
appear on the visible meshes in `objects`; mesh deltas keep their original
semantics. Replace `outliner` and `cameras` as whole arrays when present.

## Offline timeline sampling: `baku.playback-pack/1`

Use `scene.playback_pack` to drive a viewer from memory without a frame RPC
on each tick. It uses the snapshot socket and inspect grant (including paired
peers with control). Rust clients can use `ba_ui_rpc::playback_pack` with
`Query::PlaybackPack`. Each request returns one self-contained time range;
the client decides when to request the next range.

```json
{"cmd":"scene.playback_pack","params":{"session":"shot","frame_start":1,"frame_end":60,"include_skin":true}}
{"cmd":"scene.playback_pack","params":{"session":"shot","frame_start":61,"frame_end":120}}
```

Endpoints are inclusive and default independently to the scene endpoints.
Request at most 4,096 frames within the scene per call. `include_skin`
defaults to true when starting at the scene start, false otherwise. Explicitly
set it for a cold start in the middle. The actor samples a request as a unit;
use smaller chunks for interactivity. Closing the connection cancels sampling.

Start with a snapshot. Match its `scene_revision` to the pack and to each
subsequent chunk. This is the session's scene change counter, distinct from
the subscription-local `revision`. Discard cached packs after a change or
reconnect. No seek receipt or delta is generated for the temporary samples.

Read the usual JSON frame, skipping `idle`, then exactly `binary_bytes` bytes
(max 128 MiB). The header gives `schema`, `scene_revision`, `frame_start`,
`frame_end`, `frame_count` F, `fps`, `include_skin`, `offsets` and these tables:

* `animated_objects` (O): `{name,index}`. Includes cameras, armatures,
  bone children and any transform or visibility differing from the snapshot.
  Start each chunk from the snapshot and resolve by `name`, not the index
  from a previous chunk. A constant track can be absent in one chunk.
* `animated_cameras` (C): `{name,index}` in lens order. `index` points to the
  **object** transform. Projection type and sensor metadata are in the snapshot.
* `armatures`: `{name,bone_count,bone_names}` in palette order. B is the sum
  of deform bone counts. Joint numbers are local to the indicated armature.
* `skinned_meshes` (empty when skin omitted): `{object_name,mesh_hash,
  armature_index,vertex_count,bind_world_matrix,mesh_to_armature,joints_offset,
  weights_offset,positions_offset,normals_offset,preserve_volume}`. Match name
  and hash against the current visible snapshot. V is the total vertex count
  across these records. All offsets are **bytes from the beginning of the
  binary payload**. `offsets.bytes == binary_bytes`.

| `offsets` key | Little-endian data in order |
| --- | --- |
| `transforms` | `f32[F][O][16]` world matrices, column-major |
| `visibility` | `u8[F][O]` (1 visible), then zero padding to 4 bytes |
| `camera_lenses` | `f32[F][C][2]` lens mm, ortho scale |
| `bone_palettes` | `f32[F][B][16]` column-major world skin matrices |
| `skin_joints` | `u16[V][4]` |
| `skin_weights` | `f32[V][4]` normalized strongest four deform groups |
| `rest_positions` | `f32[V][3]` XYZ in armature-local bind space |
| `rest_normals` | `f32[V][3]` normals in the same space |

Use the snapshot's triangle indices, **not** a loop-expanded vertex stream.
Rest geometry is evaluated with Armature disabled. `mesh_to_armature` is
`inverse(armature_world) * bind_world_matrix` at capture. It is baked into
the local positions (inverse transpose for normals) so meshes with different
origins share one palette. Each matrix is `armature_world * matrix_channel`,
including the inverse bone rest transform. Append the armature world matrix
to a rig's palette at local slot `bone_count` for unweighted vertices. Then
`world_position = sum(weights[i] * palette[joints[i]]) * vec4(rest_position,1)`.
If a mesh moves independently of its rig, first transform the rest position
by `inverse(rig_world(t)) * mesh_world(t) * inverse(mesh_to_armature)`.

This is linear blend playback of the snapshot's geometry. It does not bake
per-frame geometry, simulation, shape key or modifier changes. Preserve-volume
(`preserve_volume:true`), segmented bones and more than four influences are
approximations. Changing topology across the bind read, multiple armatures,
modifier masks and envelopes are rejected. Use `include_skin:false` for
transform and palette sampling alone. Keep using evaluated snapshots for
exact non-linear geometry.

## Extension panel details

### `baku.panel/1`

Optional `extension.json` member:

```json
{"panel":{"schema":"baku.panel/1","title":"Layout","icon":"sliders","state_op":"state","actions":["move"]}}
```

`title` is at most 48 UTF-8 bytes. `state` must be a declared operation with
only `read` effects or none. Return a tree like this (256 KiB maximum):

```json
{"schema":"baku.panel/1","sections":[{"id":"position","title":"Position","collapsible":true,"controls":[
  {"type":"slider","id":"x","label":"X","op":"move","param":"x","value":0,"min":-10,"max":10,"step":0.1,"unit":"m"}
]}]}
```

Use unique section and control IDs. Every control has `type`, `id`, `label`.
Sliders have an optional `unit`. `toggle` (boolean), `select` (string, plus
`options:[{value,label}]`) and `color` (RGB triple in 0–1) have `op`, `param` and
`value`. Send a change as `{[param]:newValue}`. A `button` has `op` and an
optional `input` object. A `readonly` has a scalar `value`. Render labels as
text and treat input as JSON, never markup or executable code.

### Named operations and pinned assets

```js
const result = await ba.extensions.use("example.layout#move", {x: 2});
const receipt = await ba.extensions.use({id: "example.layout", op: "move", input: {x: 3}});
```

The string form returns output; the object form returns the usual
`{selected,plan,output}` receipt. Named calls resolve against the current
lock generation. Pinned `{module:"ext:…",input}` calls retain stale-selector
checks.

An asset under `assets` requires `type` (1–12 lowercase ASCII letters/digits),
`bytes` and lowercase hex `blake3`. Optional `url` must be public HTTPS,
without credentials or redirects. Optional `sha256` adds an upstream digest;
`license` is shown in fetch receipts. Both phases may call `ctx.asset(name)`
or `ba.extensions.asset(selector,name)` to obtain a read-only verified
`asset-views/<blake3>.<type>` path. The host handles missing pinned downloads
on demand, sharing `$XDG_DATA_HOME/baku/assets` (default `~/.local/share/baku/assets`)
across projects. Scripts cannot supply the URL. Prewarm before going offline:

```sh
ba ext install ./package --project ./project --fetch-assets
ba ext fetch example.layout --project ./project  # omit ID for all pins
ba ext verify --project ./project
```

A script may read its issued paths with `fs.read` and `fs.read_bytes` even
without a script root. This grants no additional directory or write access.
On Windows the default cache uses `%LOCALAPPDATA%\baku\assets` when available.

`BA_OFFLINE=1` permits local and cached assets only. CLI and MCP callers also
forward this restriction to existing sessions via `offline_assets:true`. A missing uncached pack
returns `PACK_MISSING`. Length or digest mismatches return `HASH_MISMATCH`.
Warm access checks file metadata. `verify` rehashes staged project blobs and
views without downloading optional packs.
