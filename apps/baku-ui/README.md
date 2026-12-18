# Baku UI

Native Blood director console. Open a `ba edit` directory to watch what
the agent and the farm are doing to a film: follow the current revision and
what changed in it, review picture and sound cues, compare takes, pin retake
notes to an exact frame, and steer an existing `ba` session. Nothing here
trims, moves or keyframes; the director looks and decides, `ba` edits. All
code and dependencies for the console are local to this app.

The studio uses shared dark-theme tokens on `pkg/ui`
(`src/rune_theme.blood`, `src/rune_kit.blood`). Why each control behaves the
way it does is in [`docs/UI-UX-RESEARCH.md`](docs/UI-UX-RESEARCH.md).

See [DESIGN.md](DESIGN.md) for the layout, framing and interaction rules.

## Build

Install the Blood **0.0.6** toolchain for your host
(`macos-arm64` or `linux-x86_64`), keeping `blood` and `std-store/` side by side.
Put `blood` on `PATH` or set `BLOOD_BIN` to override the executable.
Install Clang with Xcode Command Line Tools on Mac. On Linux use Clang with
C23 support, Wayland, XCB, xkbcommon, FreeType, Fontconfig and HarfBuzz
development headers and libraries, plus wgpu-native 29 and a Vulkan driver.
`WGPU_HOME` defaults to `~/.local/opt/wgpu-29` (include/ and lib/).
The native shell detects headers **at compile time**, including for headless use.
Set `WGPU_HOME` before syncing. For a local Linux SDK, unpack the headers
and libraries under `target/sdk/usr` first. Re-sync if either SDK changes.

```sh
cd apps/baku-ui
scripts/blood --version
scripts/sync-blood-ui.sh
# Live tests also require BKU1-capable ba + ba-daemon, Node.js and OpenSSL.
scripts/tear.sh
scripts/blood build baku.main -o target/baku-ui
target/baku-ui /absolute/path/to/film --session my-session
```

See [PROPERTIES.md](PROPERTIES.md) for the seeded Tear suite, fault proofs,
replay instructions and native smoke check. The suite needs `ba` on PATH.

Sync also stages HTTP, TLS, TLS I/O and their package dependencies with
`scripts/sync-client.sh`. Use the same source revision as your compiler.
Sync exports `pkg/ui` from a local Blood checkout at `$BLOOD_REPO` (default
`~/work/blood`). It replaces ignored `pkg/`
and applies `scripts/haunt.diff` there. The small adapter separates native
AX metadata from displayed text without changing the upstream host ABI.
Sync defaults to the locally fetched `origin/main`. Set `BLOOD_UI_REV` to
select another compatible revision (for example, `HEAD` in a worktree).
For the dense-layout tests, optionally symlink a real film directory to
`target/review` before running the tests. Tests read it without invoking `ba`.

## Live Scene on Apple Silicon

Use a local engine checkout with its Dawn and SDL3
dependencies already prepared. The sync script never fetches dependencies.
It stages the engine, the app's `viewport/` adapter and the studio shader in
ignored `deps/engine/`. Use an engine with `App.headless_iosurface`
and deferred shader creation. Re-sync after updating the checkout or adapter. Run
these commands **from `apps/baku-ui`** after syncing the UI:

```sh
BLOOD_GPU_REPO="$HOME/work/blood-gpu" scripts/sync-blood-gpu.sh
scripts/blood load .
scripts/blood build baku.main -o target/baku-ui
target/baku-ui --session my-session
# Or keep the film timeline available in Edit:
target/baku-ui /absolute/path/to/film --scene --session my-session
```

Capture a GPU-skinned pose from the playback pack without changing the
session frame. The capture uses the same external surface as the live
viewport. An unavailable pack or out-of-range frame fails the command.

```sh
target/baku-ui --session my-session --scene-frame 17 --screenshot target/pose.png --scale 2
```

Use a daemon supporting [session observation](../../SESSION-WATCH.md).
Connecting by name attaches to an existing session without starting it. To choose a file
or running session, launch `target/baku-ui` without arguments.
The default UI-only setup uses `scripts/sync-blood-gpu.sh --portable`
when no engine has been staged. That build retains the film monitor and
project inventory on Linux and macOS.

- **Scene timeline**: drag the bottom ruler, step with Left/Right or use
  Space to play and pause. The end controls seek the first and last scene
  frames. The scene clock reads the session's range and frame rate, separate
  from the Edit playhead. When metadata is unavailable it starts at 1–250,
  24 fps. The playhead advances with the displayed pose, wraps at the end
  and holds on a miss. Release a scrub to prioritize a missing range.
- **Local playback**: Studio requests 96-frame `scene.playback_pack`
  chunks on the watch path, including paired inspect connections. The green
  strip marks ready frames. Playing or scrubbing those frames needs no
  Blender seek. Render and extension edits synchronize the displayed frame
  first. A new scene revision or reconnect invalidates the packs.
- Studio keeps up to 512 MiB of binary tracks. The first chunk supplies
  rest vertices, joints and weights. Metal applies four influences per
  vertex using the original indexed geometry and current bone palettes.
  Held meshes share a cached color and depth pass until the view, selection,
  shading or track layout changes. The pack drives transforms, visibility
  for resident geometry, camera lenses and skinning. It approximates
  preserve-volume rigs and does not replay simulation, shape keys or
  changing topology. See the [wire format](../../SESSION-WATCH.md#offline-timeline-sampling-bakuplayback-pack1).
- If a binary session cannot supply a pack, a bounded LRU retains up to
  512 poses and mesh-slot references. An uncached pose uses binary
  `scene.set_frame` with at most one seek in flight.
- **Outliner**: search the complete session inventory by name or filter
  by type. Expand a collection, parent or name group with its disclosure.
  Search reveals ancestors without changing saved disclosure state. The
  branch uses abbreviated child labels; selection keeps the full name.
  Select a camera to look through it. The tree realizes only the rows near
  the scroll position. The watch inventory includes hidden objects, helpers
  and non-mesh types on both direct and paired connections.
- Drag to orbit, Shift-drag or middle-drag to pan, scroll to dolly. Click
  geometry to select its nearest front face. **F** frames the selection,
  **A** fits the set and **0** resets the orbit. Initial fit uses the active
  perspective camera's viewing direction. Large planar backdrops and actors
  parked outside the shot stay in the scene but do not determine its scale.
  A manual orbit is preserved through resize. **C** toggles the scene camera.
  For multiple cameras, use **Camera ▾** to choose a lens or **Free Orbit**.
  A single camera has a named toggle. The scene camera is amber; each
  frustum shows the frame, up direction and a faint extension of the field
  of view. The current view hides its own frustum. The gate outlines the shot;
  the rest of the pane shows overscan. View changes do not edit the session.
- **Clay** uses studio illumination, full-resolution ambient occlusion and
  high-quality contact shadows. The viewport smooths the visibility masks
  before applying them to the light, leaving material edges sharp.
  **Shaded** reads material base colors. Both wire modes mask out
  triangulation diagonals using the original polygon edge masks. **Lint**
  highlights local findings. Select an outliner row to follow it in the view.
- **Render** toggles a still from the session's active camera. Its highlighted
  state ends on another press, a shading change, orbit, pan or dolly.
- `cameras` and `outliner` are full replacements when present. Frame and
  transform patches leave the hierarchy intact. A legacy feed with just
  `camera` falls back to that camera and the visible mesh inventory.
- **Extension tabs** come from `ext.list` at connection time. A session
  with a bound extension project can advertise any number of `baku.panel/1`
  panels. Open a tab or change the selection to load `ext.panel`. The native
  inspector draws headings, sliders with units, switches, selects, RGB
  swatches, action buttons and scalar readouts. A change sends `ext.invoke`
  with the advertised operation and typed binary input. The panel is refreshed
  after the operation; geometry arrives separately over the existing watch.
  See [session setup and panel schema](../../SESSION-WATCH.md#session-edits-and-extension-panels)
  for extension binding, pairing and control grants.
- Blood connects to the registered session socket below `BAKU_RUNTIME_DIR`
  (default `~/.baku`) or to `farm/watch.sock` for a paired peer.
  Remote edits use the distinct `farm/control.sock` capability. If control
  is denied, the inspector stays usable in read-only mode. Ready packs
  still support local playback.
- **Scene protocol**: the daemon and both brokers must implement
  `baku.bin-rpc/1`. The client sends `BKU1` once per stream after any
  broker capability. Each little-endian envelope carries an opcode, flags,
  reserved bytes, request ID and body length. There is no JSON negotiation
  or fallback. Local session files are read at discovery, outside the codec.
  The nonblocking reader checks frame IDs, types, limits, string references
  and alignment. Mesh descriptors point directly into the receive buffer.
  A raw 32-byte BLAKE3 key identifies each verified mesh. The decoder
  distinguishes absent sections from empty replacements and keeps the
  subscription sequence separate from the scene revision.
  Each hash owns one picking mesh and GPU slot for the subscription. Moving
  an instance updates its matrix without uploading its mesh again. The
  client requests local lint on demand to keep the scene thread available
  for time changes. Use `--scene-stats` to see incoming revision and buffer sizes.
- On Metal, Dawn renders directly into a new IOSurface for each update.
  Its dimensions track both backing-pixel dimensions of the viewport, even
  across same-aspect resizes. The HUD overlays that surface.
  `take_iosurface()` waits for the producer queue. `bind_external` retains
  the completed surface in slot 2, and the viewer immediately releases its
  own reference, even on bind failure. Replacing the slot lets in-flight
  Metal work finish with the prior texture. Switching sessions or closing
  the window clears the slot. Film plates (1) and previews (3) are separate.
- If native sharing is unavailable, the viewer uses an ordinary headless
  renderer with `read_pixels` and `upload_external`. A failed take or bind
  reconnects to rebuild the mesh and skin buffers on this device. `--rgba` forces
  the fallback for comparison.
- Use `--rpc-bench --session NAME` with a release build and a disposable
  local session. It measures the initial watch response, a changed frame
  and the first 96-frame playback range. The benchmark changes the frame
  and requests restoration. Response bytes include framing and any raw data.
  Header bytes include mesh descriptors, excluding mesh and track buffers.
  After one warmup, the mean Blood decode times use 21 snapshot and 101
  delta/pack iterations, excluding I/O, mesh hashing and GPU upload.
- Use `--pack-bench` with a release build and a Metal window. After
  prefill and 16 warmup frames it verifies 240 local poses, draws and
  native submissions with no pack or frame requests. A second pass times
  the same sequence without the window, draining the GPU every eight draws
  including the last. CPU submission overlaps GPU execution. Queue wait
  and host flush are wall times; use Metal System Trace for GPU durations.
- Use `--playback-bench` on an idle session with at least five frames
  remaining. It measures five sequential cold seeks and 240 unpaced cached
  advances, 240 forced redraws, then restores the original frame. The log separates per-pose
  application time from elapsed UI time and actual draws. Identical geometry
  reuses the existing texture; UI throughput is not a GPU timing.
- Add `--orbit-bench` to an interactive session launch for 20 warmup frames
  and 240 timed orbit frames, or `--resize-bench` to change the render
  target size on each frame. Both print the active path, frame interval,
  CPU time through UI submission and time in `flush` (p50/p95), then exit.
  These timers measure submission, not when the display scans out a frame.
  Expect `IOSurface` and `readback_bytes=0` on a sharing-capable device.
- Haunt exposes `baku.viewport.3d`, `baku.viewport.shading.*`, and
  `baku.viewport.{gate,cycles}` on the floating HUD. Orbit by dragging;
  use F, A and 0 for frame, fit and reset. The Hex
  fragment includes `shading_mode`, `camera_gate`, `camera_pose`, scene
  inventory and bounds, selection and findings. Pose is `[eye.xyz,
  target.xyz, up.xyz, vertical_fov_radians, near, far]` in renderer space
  (Blender `(x,y,z)` maps to `(x,z,-y)`). Use the same `--session NAME`
  in place of the film path when exporting a standalone recording.

## Workspaces and steering

### Shared edit projects

Open **BAKU → Shared Projects** (⌘O) to see the local broker and paired
machines next to the Mac's own files. Each card shows the machine, project,
shot and frame counts, revision, grant and measured list-request time.
**Refresh** runs discovery again. A slow or offline host does not hold back
the others. Selecting a card opens its timeline; the monitor streams the
program pick, Flip, 2-Up and Wipe without staging a project on the client.

Both brokers need [remote edit support](../../REMOTE-EDIT.md). Pair them
and [publish the film on the serving machine](../../crates/ba-daemon/EDIT-CONFIG.md).
Use a read-only binding for viewing. The client addresses a project by
paired alias or endpoint ID and the 32-digit opaque project ID from the
broker, never by sending a path. The chooser supplies both automatically.

```sh
target/baku-ui --remote-project "linux:$PROJECT_ID" --frame 120
target/baku-ui --peer linux --remote-project "$PROJECT_ID"
```

`--peer-label` optionally labels the specified `--peer` in the viewer.
It does not change routing. A local broker can be selected with
`--remote-project "local:$PROJECT_ID"`. The host field in the chooser
control identity is the paired ID, so two same-named projects remain
distinct. Haunt exposes `baku.workspace.remote.<peer>:<project_id>`.

Discovery, control, playhead A/B and lookahead A/B run on separate
workers. Each stream uses the local broker capability followed by BKU1;
the broker handles iroh. Foreground generations are independent per
pane. The window accepts both requested images before showing a pair.
2-Up requests JPEGs up to 960×540 per pane; Single, Flip and Wipe request
up to 1920×1080. Playback, forward steps and settled seeks prefetch the
next eight frames on the Output tier. Decoded images share a 160 MiB,
48-entry LRU. Switching projects or losing access invalidates the cache.

With a writable control grant, click a registered take or **Pick B** to
commit that take. Loose alternates are previews. **Flag Retake** sends
the shot flag; the protocol does not carry free-text notes. **Build**
starts the host job and shows its progress. The UI submits the displayed
revision and refreshes after a write or conflict. It does not replay
failed edits. Local review files and local `ba edit` commands do not
substitute for a denied remote mutation.

For a native benchmark, add `--edit-bench --compare-take NAME` to a direct
launch with at least eight available frames remaining in the shot. Use
`--edit-playback` to pace it at the edit rate. Times cover discovery, open,
and up to 32 sequential seeks through decode, upload, layout and GPU
submission (not display scan-out). The separate
`--edit-bench --edit-disposable LABEL` **changes the selected writable
test project**: it picks a rival, tests stale revision rejection, flags
a retake and waits for a build. The label must match the disposable project.

Click the **BAKU** breadcrumb or press **⌘O / ⌘K** for the left workspace
sheet. Press Escape or click outside it to dismiss. Collapse **Live Sessions**,
**Projects** or **Files** independently. Expand a project with its triangle
to browse relative scene paths; the project name opens the film. Only
unowned scenes appear under **Files**. Choose an existing
session, a `.blend` or a film's `project.json`. **Open file…** invokes the
macOS chooser. File opens and session discovery run in a worker. The
switcher checks local and configured remote session registries with
`session.ping` and remembers the last 16 opened files under the UI home.
A `.blend` gets a new dedicated `ba` session. A film starts in Edit at
frame zero with its own flags and review state. Pick a session to monitor
in Scene. Switching does not shut down any daemon.

```sh
target/baku-ui --assets "$HOME/films:$HOME/models" --hosts studio,render
target/baku-ui --session render:layout
target/baku-ui --host render --session layout
```

`BAKU_ASSETS` is a colon-separated search path. `BAKU_HOSTS` is a
comma-separated list of authorized farm aliases or peer IDs. Both brokers
must support the binary session protocol and be paired using `ba worker`.
The viewer handles camera gestures locally. On disconnect, the last frame
is marked offline. Reconnecting builds a fresh cache from revision one.

**Director (⌘L)** opens the right drawer and focuses the prompt. Return
sends, Shift+Return splits a line, Up/Down revisit lines, and Escape
restores viewport shortcuts. The [native HTTP/SSE package](packages/opencode_client/)
runs on a dedicated invocation of the app's own executable, without a CLI
client. A private stdin pipe carries the request, while the window consumes
progress snapshots without blocking on the network. **Stop** interrupts the
active turn. The scene stays interactive while tools run and text arrives.

The compact connection row shows **Local** or the server host and the
current conversation. Click to edit the endpoint, Basic credentials or
bearer token. **Browse sessions** lists recent conversations; choosing one
attaches it and shows its latest reply. **New session** clears the conversation
ID and **Use Local** restores automatic discovery. **Apply** commits edits.
The session created on the first send is reused for follow-ups.

```sh
# Discover the local service and use an existing scene:
target/baku-ui --session layout
# Remote OpenCode server and remote scene (independent settings):
target/baku-ui --session render:layout --opencode-server https://studio.example
# Continue an existing conversation:
target/baku-ui --session layout --opencode-session ses_example
```

`--opencode-server` overrides `OPENCODE_SERVER`. For explicit servers,
`OPENCODE_USERNAME`, `OPENCODE_PASSWORD` and `OPENCODE_BEARER_TOKEN` can
supply starting credentials. `--opencode-directory` selects a directory
on the OpenCode server. For local discovery the client reads the service
registration. Credentials are not included in the transcript or scene
context. Scene edits require the server to have access to the named daemon.

Every send snapshots the host, session, blend, selection, camera, shading,
findings, frame and shot, so subsequent clicks do not retarget a pending turn.

Haunt exposes `baku.workspace`, `baku.workspace.session.<address>`,
`baku.workspace.{blend,film}.<index>`, `baku.director`, `baku.director.prompt`,
`baku.director.send`, `baku.director.transcript` and `baku.director.connection`.
The connection form exposes `baku.director.server`, `baku.director.session`,
`baku.director.credential`, `baku.director.list`, `baku.director.attach.<id>`,
`baku.director.local`, `baku.director.new` and `baku.director.apply`. Hex records `host`,
`session`, `connection`, drawer and director status with the scene context.

## Review

- **Steering bar**: the left trigger names the project. An explicit
  `project.json` title takes priority over a folder name. A separate session
  label appears when it helps identify the workspace. Open the revision to
  review differences and mark them reviewed. Workers appear only while active,
  with the full list in Farm. The compact layout keeps a 16 pt right inset.
- **Cancel Job** appears only with a running job in the selected session.
  The first press arms an inline question for four seconds. A second press
  confirms the same job. Escape, a different action or expiry disarms it.
  No key ever cancels a job.
- **Single** (`1`) shows the program pick. Click **Compare** (`2`) for **2-Up**
  or press `3` for **Wipe** and drag across the picture. **Swap** (`X`)
  exchanges the panes. **Flip** (backtick or the A/B buttons) shows one side
  at a time; unpinned Flip ends at the cut.
- **Take for B** in the Shot inspector previews any take. By default B follows
  the same timeline frame on the nearest rival. With one take it follows the
  previous shot (next at the start), holding the last frame on shorter clips.
  **Pick B** commits a same-shot alternative through `ba edit apply`. Preview
  and Swap leave the program pick, retake notes and agent context on A.
- **Pin B** (`P`) in Single holds the current frame and opens 2-Up. In a
  comparison it holds the displayed B instead. Scrub or jump to any shot for
  A. **Unpin B** restores linked playback. Single clears the comparison.
- **Transport**: Space plays/pauses picture, arrows step one frame, `[` / `]`
  jump shots. The readout pairs time (`MM:SS.CC`, the same string the context
  carries) with the frame. Playback follows the picture clock; this version
  doesn't play sound. While a note is being typed, these keys type.
- **Timeline**: drag the ruler to scrub, click a shot or a cue to select it.
  `-` / `+` zoom about the playhead, which keeps its place on screen; `0`
  fits the film. A wheel over the timeline slides the view, with Cmd (Ctrl on
  Linux) it zooms a fifth at a time about the frame under the pointer. Zooming out
  stops at the first film edge to keep that anchor; Fit resets both edges. The
  strip along the bottom is the whole film. None of these move the playhead;
  when it is left off screen a **Playhead** button offers the way back.
  Ruler labels step so they can never touch, and cuts reach up into the ruler.
- **Audio lanes** show simultaneous cues in separate rows, each with its
  measured envelope (read from the cue's own PCM WAV; a missing or float
  source draws none), its FX and ducking tags and its gain. `S`, `M` and `–`
  on a lane solo, set aside or fold it. They are looks for the review and
  change nothing in the mix or the published context. The master readout is
  the configured delivery target; an analysed cue shows where it sits on the
  same scale.
- **Shot**: selecting a take runs revision-checked `ba edit apply` with
  `take.pick`. Build runs `ba edit build` at the displayed revision. The
  timeline is reloaded when `project.json` advances. A lint finding selects
  the object at fault.
- **Scene**: the same `ViewportSurface` at full size beside the scene's
  objects, the camera's lens and the lint findings; an object a finding names
  carries its mark. `stage_view` only consumes an image handle and aspect
  ratio. With a connected session and the Metal adapter it displays
  [live 3D](#live-scene-on-apple-silicon); otherwise it displays the plate.
- **Farm**: choose the live session matching the shot. Lint checks that
  session at the local source frame. Cancel Job targets the displayed session
  job via `ba job.cancel`, not an `edit build` subprocess. The UI never opens
  a blend in a running session. `ba` must be on PATH. `--session` or
  `BAKU_SESSION` selects the initial session. `--farm FILE` overrides
  `~/.baku/farm/status.json`. Optional `~/.baku/ui-workers.json` maps full
  worker IDs to short display names.
- **Retakes**: enter a note and pin, or use Flag Retake anywhere. The row
  above the button shows the exact address the note lands on (revision, shot,
  take, frame). Click a pin to jump. A pin whose shot has since moved to
  another take says so (`Take moved on: p2 → p3 since r20`); pins are never
  re-timed or dropped. A same-take pin also warns when its shot changed after
  pinning, even if an undo restored the pick. Pins persist in
  `ui-flags-<project-key>.json` under the UI home. Copy Agent Context copies the current snapshot as JSON.

The reader follows catalog pages, pinned scenes, takes, source ramps, reel
blobs, image assets and numbered PNGs. Unregistered shots can supply
`shots/<shot>/scene.json` with `blend_path`, `camera` (`name`, `lens_mm`),
and `objects` (names or objects with `name`). For example, in an already
open session, this read-only query prints the optional inventory:

```sh
ba --no-start --session my-session script.run --code \
  'const c=C.scene.camera;return {camera:c?{name:c.name,lens_mm:c.data.lens}:null,objects:Array.from(C.scene.objects,o=>o.name)}' |
  jq .result
```

`baku.take/1` directories are read-only. `sources.json`, when present, maps
exported cuts back to their original shot and pick. The monitor displays
decodable plates; EXR-only deliveries retain timeline/context but need PNG
previews. Transitions are not recomposited. Offline media never reuses a
previous shot's pixels.

## Haunt and Hex

The slab tree supplies presented bounds, label, value, and an identity for
every control. macOS exposes `baku.monitor`, `baku.playhead`,
`baku.timeline.clip.<shot>`, `baku.timeline.stem.<id>`,
`baku.inspector.take.<take>`, `baku.farm.worker.<id>` and `baku.action.*`
as AX identifiers. Further uses of one shot append the placement ID.
This revision adds, without renaming any of those: `baku.revision`,
`baku.review.ack`, `baku.compare.A` / `.B`, `baku.compare.open`,
`baku.compare.take.<take>`, `baku.compare.pin`, `baku.compare.swap`,
`baku.compare.pick`, `baku.monitor.A` / `.B`, `baku.transport.*`,
`baku.zoom.*`, `baku.playhead.reveal`, `baku.track.<role>.solo` / `.mute` /
`.fold`, `baku.lint.finding.<n>`, `baku.scene.object.<name>`,
`baku.retake.<n>` and `baku.session.<id>`. `baku.action.cancel` keeps its
identity and value while it is armed. Every button and field in every view
carries a `baku.` identity; the tests refuse a frame where one does not.

Interactive actions atomically replace `~/.baku/ui-context.json` and append
one matching line to `~/.baku/ui-events.jsonl`. `baku.ui.context/1` uses Unix
milliseconds, zero-based frames and half-open cue ranges. `take_pick` records
the requested take alongside the displayed take; the subsequent `revision`
event records the committed pick. Camera, `viewport_mode`, `selected_objects`,
clip/source coordinates, active stems and pinned flags travel with the frame.
The AX monitor also carries the revision, active stem IDs and pinned flags.
The schema is unchanged; `compare`, `reviewed` and `select_finding` are new
values of `event`. These are local inputs for Hex; no `ba` MCP payload
changes are required.

## Reproducible capture

```sh
target/baku-ui /path/to/film --frame 1600 --left 1280 --span 528 \
  --tab audio --stem music.flood --diagnostics meter.json \
  --lint lint.json --since 25 --screenshot target/audio.png
```

Tabs: `shot`, `audio`, `retakes`, `farm`. `--scene` selects Scene.
`--diagnostics` accepts the JSON from `ba edit get --args '{"wav":"…"}'`.
`--flags FILE` imports a JSON array of pins; `--home DIR` isolates UI data
while `BAKU_RUNTIME_DIR` selects session discovery. `--since REV` sets the revision the change marks
compare against. `--press ID,ID` presses controls by their `baku.` identity
before the capture, through the same path Haunt uses, to show a state:

```sh
target/baku-ui /path/to/film --frame 1600 --tab farm \
  --press baku.compare.B,baku.track.sfx.solo,baku.action.cancel \
  --screenshot target/states.png
```

`--screenshot` renders 1440×900 offscreen and exits without publishing
events or launching `ba`; `--scale 2` renders the same frame at 2880×1800
with half-point hairlines. `--gallery` shows the kit on one page, for judging
its materials on a new host. `--frames N` bounds the native window loop for
launch testing.

### Hand off a recording

For a Hex recording, use its capture start and end (Unix milliseconds) to
emit a **ScrawlBundle fragment**. This is a local export, not automatic
ingestion by Hex. It doesn't edit an existing recording.

```sh
target/baku-ui /path/to/film --hex-start-ms "$START" --hex-end-ms "$END" \
  --hex-out target/context-fragment.json
```

The fragment contains the last pre-recording `context` and per-key
`contextChanges` (`{t,key,value}`, `t` in milliseconds from capture start).
Merge them with the recording's existing context and time-sort the combined
changes. The projection keeps short `baku.*` fields separately for the agent
summary and includes lossless JSON strings in `baku.active_stems_json` and
`baku.retake_flags`. Refer to the original event at `START + t` for full provenance.
Playback updates the live snapshot on displayed frames and logs play, cut
and pause boundaries; only interactive seeks log individual scrub events.
