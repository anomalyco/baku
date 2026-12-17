# Remote edit · baku.bin-rpc/1

The project, history, media and build outputs stay on the serving machine.
[Configure the serving broker](crates/ba-daemon/EDIT-CONFIG.md) and pair
using [the existing session transport](SESSION-WATCH.md). No projects are
published by default. A pairing can inspect all explicitly published projects.
`control_peers` plus a writable broker are required for apply and build.

```sh
# Serving host, using an existing paired worker installation
ba-daemon --farm-worker --resume --read-only \
  --edit-project "$HOME/work/film" --edit-project "$HOME/work/trailer"

# Client, using its already running broker
cargo run --release -p ba-ui-rpc --example edit_probe
cargo run --release -p ba-ui-rpc --example edit_probe -- PEER
cargo run --release -p ba-ui-rpc --example edit_probe -- PEER PROJECT_ID --frames 24
```

`--disposable` **switches takes and builds** on the specified test project.
It also checks stale revision rejection. `binary::exchange` is the one-shot
Rust API; `binary::project_chooser` reports hosts as their results arrive.

## Blood decoder contract

Reuse the exact BKU1 transport and common error envelope. After the local
capability send `BKU1`, then `op:u8 flags:u8 0:u16 id:u32 size:u32 body`.
Integers and f32 are little endian. No padding. `s` = u32 byte length + UTF-8,
`[T]` = u32 count + packed items, `?T` = presence bool then T if true,
`b` = bool byte 0/1. `p` = project_id:s (32 opaque ASCII hex digits).
Use local flag 2 to prepend the destination peer:s. The proxy strips that
prefix before opening the QUIC stream. Responses have no magic or flags;
match the request id, then the reply opcode or `80 code:s message:s hint:s`.
One edit RPC per stream. All media and metadata use these binary fields.

| Request (hex) | Request body | Reply (hex) | Reply body |
|---|---|---|---|
| 20 EditPeers (local only) | empty | a0 | [peer:s] |
| 21 EditListProjects | empty | a1 | [Card] |
| 22 EditSnapshot | p since_rev:?u64 | a2 | ?View (absent = NotModified) |
| 23 EditFrame | p shot:s take:s source:i32 max_width:u32 max_height:u32 format:u8 slot:u8 generation:u64 prefetch:b client_id:u64 | a3 | width:u32 height:u32 format:u8 source:i32 slot:u8 generation:u64 byte_len:u32 raw bytes |
| 24 EditApply | p expected_rev:u64 client_op_id:s Op | a4 | new_rev:u64 Op |
| 25 EditBuild | p expected_rev:u64 | a5 | Job |
| 26 EditBuildStatus | p | a6 | Job |
| 27 EditPeerNames (local only) | empty | a7 | [(peer:s name:s)] |

```text
Card = p display_name:s host_label:s revision:u64 fps_num:u32 fps_den:u32
       total_frames:u32 shot_count:u32 upgraded_count:u32 editable:b
       last_modified_unix:u64 poster:[u8]
View = revision:u64 label:s timeline:s editable:b fps_num:u32 fps_den:u32
       total_frames:u32 width:u32 height:u32 [Clip] [Shot] [Stem] Job
Clip = id:s shot:s start:u32 end:u32 source_in:i32 [(record:i32 source:i32)]
Shot = id:s pick:s retake:b [Take]
Take = id:s start:i32 end:i32 registered:b camera:s lens:f32 [object:s]
       [(available_start:i32 available_end:i32)]
Stem = id:s start:i64 duration:i64 gain:f32 peaks:[u8]
Job  = id:u64 revision:u64 state:u8 progress:u32 error:s hash:s
Op   = 00 shot:s take:s                 take.pick
     | 01 shot:s                        flag retake
     | 02 shot:s                        clear retake
     | 03 shot:s take:s from_take:s     take.add
```

1. Fetch `20` and optional aliases (`27`) locally. Include the local broker
   by omitting the peer flag. Issue `21` in parallel for each paired ID and
   render each result immediately. Address a project by **(peer, p)**.
   `poster` is an optional JPEG (0–16 KiB); `upgraded_count` counts shots
   with alternatives. Neither the registry nor the protocol browses paths.
2. Fetch `22` without a revision, then poll with the last seen revision.
   Loose takes can appear independently of the project revision. After a
   change to the set of available loose files the broker returns a complete view
   on each poll at that revision, so every connected client sees the change.
   Loose cache hits recheck the BLAKE3 of scoped source bytes. Only sealed
   blobs use the immutable fast path.
   Times are half-open. Clip knots are local-record/source pairs. Available
   intervals describe indexed pictures, including holes in loose takes.
   Empty camera/object metadata means unavailable. Stems use 48 kHz samples,
   linear gain and up to 512 unsigned pre-fader amplitude bins (0–255).
3. Use signed source coordinates for `23`. Formats: 0 packed RGB8, 1 packed
   RGBA8, 2 JPEG, 3 PNG. Width zero requests native size; otherwise fit within
   both limits (height zero = unrestricted), never upscale. Slot 0 = A, 1 = B.
   Choose a fresh random `client_id` per UI instance. Increase nonzero
   generations per (project, slot). Retry the same generation only after
   `Busy`, if the pane still wants that frame. Ignore stale replies
   and stream resets after moving the playhead. Speculative reads set
   `prefetch` and never claim a foreground generation.
4. Send `24` on the local control socket. Reuse the same operation ID only
   for the same retry. On `RevisionConflict`, refresh before deciding whether
   to reapply. `take.add` names a registered take or a contiguous, indexed
   PNG alternate (up to 512 frames). Only registered takes can be picked.
   Retake flags are undoable, cut-local notes. `ReadOnly` denies mutation.
5. `25` starts or returns a matching active job; a different active revision
   returns `Busy`. Poll `26` independently of `since_rev`.
   Job states 0 idle, 1 running, 2 done, 3 failed. Stage progress 0–1000.
   `hash` is the primary master BLAKE3. A remote build requires the host
   codec bundle and a sealed cut; no renderer is launched.

Edit RPCs share the existing authenticated iroh routes and revocation domain.
Control 100 covers apply/build/status, Interactive 80 the chooser, snapshots
and playhead, Output 40 prefetch, Bulk 10 native lossless. The render link
holds its own control permit. UI control admission is separately bounded.
Broker requests are capped at 4096 bytes, metadata at 4 MiB, frames at
64 MiB, 8192 per side and 16,777,216 pixels. The encoded LRU is shared
across bindings (256 MiB, 1024 entries). Errors include `UnknownProject`,
`FrameUnavailable`, `Superseded`, `Busy` and `EditUnavailable`.

## Admission and measurement

A connection remembers up to 64 active (project, client) pairs and evicts
idle entries first. Foreground frames have four decode permits. Explicit
prefetch has one. The broker also looks up to twelve frames ahead for
viewport JPEGs, admitting at most four speculative jobs without waiting.
All three paths use the same eight-worker Rayon pool. Each accepted stream
can retain its response until QUIC finishes, even after eviction from the
LRU. Builds share a single non-queuing encoder permit. One project has at
most a million indexed frames, 128 MiB of file-index strings and 4 MiB of
serialized view data. These are separate bounds, not a process RSS limit.

For the Linux release smoke workload, use a 1 GiB peak RSS acceptance
budget per server: two 1080p project bindings, simultaneous two-pane
JPEG requests and a native three-frame build on disposable media. Record
`VmHWM` for the server PID printed by the ignored `edit_lan` fixture.
The smoke budget is specific to that workload, not a sizing estimate for
8K EXR exports. Run the live project only on the separate read-only fixture.
