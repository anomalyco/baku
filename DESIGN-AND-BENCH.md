# Baku Edit — design and measurements

`ba-edit` is a Rust library. An editor can open and revise a project, mix
and play audio, load a filmstrip or review a delivery without a Blender
process. `ba-frames` is the shared source-frame implementation. Neither
imports a CLI, MCP server, GUI, Blender or FilmCraft.

**Size.** The `ba-edit` library is 7,977 physical Rust lines across `src`,
including inline tests; 7,352 lines before each file's `#[cfg(test)]`
module (6,757 nonblank, non-comment). Its separate integration tests add
1,141 lines. `ba-frames` is 916 library + 388 integration test lines. The standalone
fast gate is 921 lines including its packet oracle and latency study.
`cargo tree --edges normal -p ba-edit-fast` contains no Blender FFI crate,
CLI, MCP, daemon, FilmCraft or GUI crate. Only the application and
test adapters depend on the command layer.

## Build and use

Linux x86-64 and macOS arm64 release builds link a private movie codec
library under `lib/edit` from the pinned FFmpeg 8 archives before discarding
the SDK. Windows x64 builds `lib/edit/ba_media.dll` as a PE export forwarder
to the FFmpeg 8 DLLs beside `ba.exe` in `bin`. The staging and ZIP gates
verify all forwarded symbols. Project editing and history do not load it.
A standalone Linux build can use:

```sh
export BAKU_EDIT_FFMPEG="$HOME/src/blender/lib/linux_x64/ffmpeg"
export BAKU_EDIT_LIB_DIR="$PWD/target/edit-codecs"
tools/build-edit-codecs.sh "$BAKU_EDIT_LIB_DIR"
cargo build --locked --release -p ba-cli -p ba-edit-fast
export PATH="$PWD/target/release:$PATH"
ba edit init --project reel --size 1280x720 --rate 24/1
ba edit apply --project reel --rev 0 --id open-v1 --ops '[
  {"op":"take.add","shot":"open","take":"a","media":{"available":[0,48],
    "source":{"kind":"card","title":"BAKU","ink":[245,245,225],"background":[36,48,78],"blink":[22,29]}}},
  {"op":"clip.set","clip":{"id":"intro","shot":"open","at":[0,48]}},
  {"op":"profiles.set","profiles":["sdr","phone","web","hdr10"]}
]'
ba edit get --project reel --range 5:35
ba edit build --project reel --rev 1
ba edit verify --project reel
ba edit sheet --project reel
ba edit index --project reel --args '{"step":6}'
ba mcp --edit reel
```

`--timeline @timeline-input.json` can populate a new project. `--ops @edits.json`
and `--ops -` take a batch. A `take.add` creates a shot with its first pick;
adding a later alternative never changes the pick. `clip.set` inserts or
replaces a placement by ID. Use `take.pick` to swap an immutable take,
`roll` or `beatcut` to move an edge, `slip` to move media under a placement,
and `chapter.set` for promised lengths. Batches validate the **final** cut.
An explicit solid/black clip owns any otherwise empty picture time.

For a mix, for example, the following batch assumes those WAVs have
already been put inside the project directory:

```json
[
  {"op":"stem.set","stem":{"id":"voice","role":"dialogue","source":"voice.wav","at":48000,"source_in":14400,"samples":24000}},
  {"op":"stem.set","stem":{"id":"music","role":"music","source":"music.wav","samples":96000,
    "duck":{"key":"voice","depth_db":6,"attack":960,"release":12000},"fade_out":2400}},
  {"op":"audio.set","stem":"music","gain_ratio":[6,5]},
  {"op":"note.add","id":"n1","record_frame":25,"text":"Check the blink here."}
]
```

Directories and WAV files are project-relative. On ingest, an omitted digest
is filled from file bytes. For a portable copy see the project layout below. Local
`.baku-edit` contains only regenerable working data and locks.
`masters/current.json` points at one complete generation. Never choose a take
by enumerating a directory or reading its modification time.

## The project is the edit

`Project::open` accepts the project directory or its `project.json`.
`Project::summary()` returns one read barrier: `revision`, BLAKE3 `root`,
`catalog.{active,scenes,media,shots,timelines}`, undo and redo links, and
named bookmarks. A page ID is the BLAKE3 of its exact JSON bytes. A file
ID is the BLAKE3 of its original bytes. Document locators are project-relative.
A scene registration captures the `.blend`, scene and camera names, source
bounds, settings, registration revision and dependency pins. Loading a take's
scene via `take_scene` and `scene_inputs` resolves the registered versions it
actually used, even after the current scene, shot pick or texture changes.

```text
project.json                           one atomic head; baku.project/1
history/{scenes,media,shots}/<b3>.json immutable metadata pages
history/timelines/<b3>/timeline.json   arrangement, baku.edit/1
history/reels/<b3>.json                source proof, frame receipt and blob per frame
history/revisions/<rev>.json           ordered operation, resulting head and stack links
history/operations/<id-hash>           durable idempotency lookup
history/prepared.json                  present only during an interrupted/ongoing commit
media/blobs/<b3>                       original files, independent of import paths
media/index/<b3>/<kind>/               asset facts, peak levels and thumbnail pages
.baku-edit/                            local locks and regenerable derivatives
masters/<generation>/                  MP4(s) and proof.json
masters/current.json                   single published generation
```

Move `project.json`, `history/` and `media/` together. Retain `masters/`
for delivered versions. No mutable database, path aliases or symlinks to
an author's changeable originals. Imports stream to a private staging file,
hash while copying, and install without clobbering an existing blob. An
aborted import can leave unreferenced immutable bytes; no partial catalog
becomes visible. `Source::Frames` and `Source::Sequence` are intake forms:
each resolves to `Source::Reel` with verified PNGs including the handles.
A bare `Source::Scene` is a request against a frozen renderer proof, not
a delivery of its pixels. Use a sealed reel for independent offline builds.

Scene and media registration example (paths under `reel/`; for production
use real sources, and set the canonical raster/rate for the take):

```sh
ba edit apply --project reel --rev 1 --id stage --ops '[
  {"op":"media.set","id":"screen","kind":"texture","path":"inputs/screen.png"},
  {"op":"scene.set","id":"room","path":"scenes/room.blend","scene":"Scene",
   "camera":"Camera","available":[1,97],"dependencies":["screen"],
   "settings":{"canvas":[1280,720],"rate":[24,1],"engine":"CYCLES","samples":64}},
  {"op":"take.add","shot":"open","take":"room-02","media":{"scene":"room",
    "available":[1,97],"source":{"kind":"sequence","directory":"renders/room-02"}}},
  {"op":"timeline.add","id":"phone-cut","copy_from":"main"},
  {"op":"timeline.select","id":"phone-cut"},
  {"op":"take.pick","shot":"open","take":"room-02"},
  {"op":"clip.set","clip":{"id":"intro","shot":"open","at":[0,48],"source_in":13}},
  {"op":"profiles.set","profiles":["phone"]}
]'
ba edit summary --project reel --scene room
ba edit get --project reel --sequence main --shot open
ba edit index --project reel --media screen
ba edit snapshot save daily --project reel --rev 2 --id mark
ba edit apply --project reel --rev 3 --id exposure --ops '[
  {"op":"grade.set","grade":{"exposure_milli_ev":350}},
  {"op":"mastering.set","mastering":{"gain_ratio":[4,5],"ceiling_mdbtp":-1000}}
]'
ba edit snapshot diff daily --project reel
ba edit undo --project reel --rev 4 --id u1
ba edit redo --project reel --rev 5 --id r1
ba edit snapshot restore daily --project reel --rev 6 --id restore
```

`timeline.add` shares pages until an arrangement changes. Picks, placements,
chapter contracts, beat anchors, ramps, grades, masters, notes and sound lanes
are per cut. The scene registry, bin and available takes are shared.
`media.set` advances a named bin entry. Audio placements bound via
`"media":"voice"` follow updates to that ID. Replacing a stem by path
allocates a fresh implicit binding so other cuts keep the waveform they
actually play. Image takes and scene inputs pin their exact original asset
version. `Project::asset_index` (CLI `index
--media ID`) produces a keyframe/thumbnail/peak index as applicable to the
media kind. Cached facts carry the BLAKE3 of the source; an old or mismatched
index is regenerated. It indexes verified Baku-shape MP4, 48 kHz WAV, PNG and JPEG;
a generic `reference` remains opaque. A title can be a pinned raster or
a native card. `ba edit help OP` gives a single JSON operation example.

Under the project lease, validate the journal tip **before** checking a retry
key or expected revision. If only `project.json` was rolled back, follow the
contiguous records that hash-link to that exact head. Source ingestion and
immutable page preparation run outside the lease; the writer rechecks both
the head and replay key before commit. Sync the prepare, replace `project.json`
atomically, link the prepared record into its revision slot without replacement,
sync the operation index and retire the prepare. Recovery accepts an installed
slot only if it is byte-identical. Journal directories, nested metadata pages
and files must stay local to the root; links and junctions are rejected.

Undo and redo use two persistent linked stacks. `Project::undo(rev,id)`,
`redo`, `snapshot_save`, `snapshot_restore` all append new revisions.
A new edit after undo clears redo. A named bookmark preserves both stacks;
restoring one is itself undoable. `snapshot_diff(name, other)` compares
catalog and pick references to a second bookmark or the current head.
Controls follow metadata pointers; they never read or copy render or audio
bytes. Old immutable pages stay reachable after restart. `at_revision` and
`deltas` let a native client catch up in order.

## Boundaries

* `Project::init`, `snapshot`, `apply(expected_revision, op_id, ops)`,
  `deltas`, `edit_get(range, cursor, limit)`: one local OS file lease.
  Idempotent requests return their original revision. A build takes the
  lease at snapshot and publication, **not** while encoding. It cannot promote over
  another revision. `note.add` captures `(rev, shot, take_hash, record_frame,
  source_frame)` at the reviewer's original snapshot. For a cut newly
  created in that very batch, it captures the first committed frame map.
* Rune can keep a `Timeline` snapshot, call `window` on viewport moves,
  catch up via revision deltas, and use `media_index` for keyframes, atlas
  pages and per-channel min/max/RMS levels. Pull stereo `AudioSource::read`
  on a decode thread. `time::Playback` uses consumed sample frames less
  output latency. The displayed frame owns `[S(f), S(f+1))`; dropping
  video never moves the sound clock. `request` adapts serde values on top
  of those Rust operations. `ba mcp --edit DIR` adds one local `edit` tool.
  `ba_describe {"command":"edit"}` returns the contract on demand.
  `project.open` and `project.summary` address only that bound directory;
  `edit.get` and `media.index` also accept the short `get`/`index` forms.
* `Tick(i64)` is 254,016,000,000 per second. For a reduced rate `p/q`,
  `S(f) = nearest_away(f × 48000 × q / p)` with signed `i128` intermediates.
  Frame zero is presentation zero. Record-local retime knots map exactly to
  source boundaries; hold sampling, including reverse. An incoming transition
  replaces `[cut-left, cut+right)` using real media handles, exact endpoints
  and linear-light dissolve/dip or wipe. Window pagination includes both
  contributors anywhere in this interval. Time does not grow at a join.
* `Source::Frames` pins numbered `frame_####.png` files. `Source::Sequence`
  pins a `frames.json` delivery, including the renderer's actual frozen proof.
  `Source::Scene` takes that proof directly. `Project::build_with` accepts a
  host renderer `(frozen, dirty_run, fresh_stage)` for missing scene frames;
  ordinary `build` consumes verified frames and available originals. The
  library neither drives a user's open scene nor fabricates missing pictures.
  `take_frames` retrieves a bounded source window of pinned blobs and
  receipts for a review client.
* For cross-client reuse set **the same absolute `BAKU_FRAME_STORE`** before
  starting the rendering daemon and the editor. An eligible `render.sequence`
  writes `frames.json` and `frame-report.json` alongside the numbered PNGs.
  E.g. if its `out_dir` is `reel/plates`, add a take with
  `{"available":[1,51],"source":{"kind":"sequence","directory":"plates"}}`
  and use `source_in:1`. Output copies can be regenerated from verified blobs;
  the editor can also refill a new store from those pinned copies. Without
  the opt-in, sequences still use empty staging, strict CRC/IEND, raster and
  decode checks. Validate the entire IDAT zlib stream across chunks, including
  the scanline count and Adler trailer. A cold sequence retires old delivery
  sidecars before replacing its first frame. On the default path, return the
  GPU slot after the last native render, then check PNGs and compute stats
  on up to four bounded CPU lanes. There is no receipt hashing on this path.
  One-off stills never consult a frame store.
* The actor reports stats for each verified frame, counts `cache_hit` frames
  before native work and sends the exact pending frame numbers over the
  private renderer link. This distinguishes a sparse repair from a regular
  stride. MP4 encoding is bracketed by `encode`/`encoded` so the progress
  deadline excludes it. Hidden `.ba-render-*` stages carry OS locks; a
  failed worker's parent and the next render sweep abandoned stages without
  removing live ones. Verification errors name the public frame.
* The sequence adapter hashes a canonical SDNA save with full SHA-256
  references, effective settings, build, bundled color tables and renderer
  cohort once per sequence. Both author and worker install the build identity.
  `sequence-machine:v1` includes CPU model and ISA, installed driver and
  mapped runtimes (including Mesa) even for CPU jobs. GPU renderers also
  identify the active backend and compute devices. Missing build or machine
  identity forces cold evaluation; CPU probing does not initialize NVML.
  Binary `char[]` members (including constraint axes) are preserved; only
  known C strings are normalized. `baku.take.v3` invalidates earlier renders
  whose pixels could depend on the particular run used to produce them.
  Every sequence run, cold or sparse, calls `ba_render_frames` with explicit
  frame numbers. A request's start, end and step select frames. Drivers and
  View Layer shader attributes see the **authored** scene range and step,
  which are part of the digest. A repair never changes those inputs.
  Reuse is conservative: whole sealed scene by default, explicit per-frame
  influence only where known. Geometry Nodes imports that can resolve paths
  during evaluation take the cold path, as do other unsealed inputs, dirty image buffers,
  history-dependent data and unknown color inputs. Per-take leases coalesce
  overlapping misses.
  Sparse runs split **before** the chunk cap; damaged newly written slots
  get one targeted retry. Separate file and interpreted-pixel hashes allow
  equal pixels to stop invalidation.
* **Store maintenance:** choose a dedicated `BAKU_FRAME_STORE` directory.
  When idle, cap its PNGs and receipts with `Store::prune(bytes)` or, for
  example, `cargo run --locked -p ba-frames --example prune -- 10737418240`
  for 10 GiB. Zero clears cached frames. This explicit operation keeps
  newest receipts first, counts shared blobs once, and removes orphans and
  unused leases. It refuses to race active renderers or editor builds;
  independent clients holding returned paths should hold `Store::pin()`.
  Project media and delivered outputs are separate. A bare scene take may
  need to be rendered again after eviction.
* Composition keys exclude revisions, notes and record positions. Independent
  clip-local GOPs (≤48 frames) start with an IDR; encoding has no open GOP
  or B frames. Cache hits require payload+recipe integrity. The muxer checks
  equal headers and stamps cumulative frames in `1/p` units. SDR, phone
  (short edge ≤720), web and HDR10 use distinct video recipes. Input is
  display-referred sRGB. SDR keeps those codes and is tagged with the sRGB
  transfer, so players show the picture as it is. HDR10 maps diffuse white to 203 nits in BT.2020
  PQ, 10-bit HEVC `hvc1`; it does not recover scene-linear highlights.
  Web is a quality preset, not a guaranteed byte cap.
* Sound uses 48 kHz mono/stereo PCM16/24/32 or float32 WAV, rational gain,
  fades, ordered automation, balance, optional Doppler and a pre-gain
  dialogue detector. The detector and audible signal share the same source-time
  interpolation. Each 24,000-sample PCM block keys the active inputs and
  incoming duck state. The checkpoint stores exact `f64` bits. Measured
  stereo-linked attenuation protects the master; decoded delivery above
  −1 dBTP is rejected. An audio edit may require one continuous AAC print;
  arbitrary independent lossy AAC splices are not assumed safe. Picture edits
  reuse the exact AAC packets. Movie clock 48,000, negative priming PTS,
  short final packet and explicit edit list give `S(end)` played samples.
* The media seam is a lazily loaded, ABI-checked private FFmpeg SDK
  (x264, x265, AAC, MOV, decode). Rust owns timing, compositing, DSP, caching,
  QA, scheduling and packet placement. No external media process in a build.
  Every published file is decoded through EOF. The Rust MP4 reader separately
  checks sample tables, sync indices, media times, edit duration and faststart.
  BS.1770 and true peak use `ebur128`. Drain the peak interpolator with
  silence after recording integrated loudness; padding never extends the
  presentation. Signed lag correlation uses the same overlap for every
  candidate, including on short edits. Ambiguous or silent windows report
  no lag estimate. Review pages come from decoded output.

The design takes timing, mixer and edit-list semantics from
`kommander/filmcraft@2ae9887f`, chapter/take and beat controls from Slasher,
and scoped evidence from HyperFrames. No upstream editor or UI dependency.

## Blood Motion interop (`ae/main@0bcaec7`)

`Take.events` stores contacts and other triggers in **source picture time**.
Empty lists are omitted, preserving previous take digests. Sealing plates
preserves the signed `available` interval including handles. Picture `P` in
Blood Motion is `source_frame - available[0]`: with `[1,301)`, picture 270
is source frame 271. For example:

```json
{"id":"cup_impact_01","kind":"contact","source_frame":271,
 "sub_frame_ppm":250000,"sample_offset":500,"tags":["rigidbody","wood"],
 "world_pos_mm":[120,-40,0],"uv_ppm":[520000,610000],"intensity_ppm":850000}
```

IDs are unique within a take. Order by `(source_frame, sub_frame_ppm, id)`;
phase is in `[0,1000000)`. `clip.record_frames_for(271)` returns every
matching absolute record frame in the clip's half-open span, equivalent to
`motion project sample edit.json --clip take --picture 270`. `timeline.resolve_events(None)`
uses all placements of the selected takes; `Some("take")` limits it to that
clip ID. Slips, ripples, freezes, repeats and reverse ramps all use the same
picture sampler. For each match at `f`, the exact audio location is `S(f) +
sample_offset` (signed, default zero). The phase orders source events and
is never added a second time. These queries are Rust APIs.

Display PNGs carry an explicit `sRGB` chunk for the Metal straight-alpha
path. Preserve imported images and native sequence bytes as delivered.

**Phase 2** (planned):

* `ba edit export --format bm-take`: seal a relative-path, SHA-256-verified
  `baku.take/1` manifest with frame origin, events, Blender `matrix_world`
  cameras in meters, aligned 48 kHz stereo PCM24 and zero-PTS CFR ProRes
  4444 or FFV1 plates for `clock:"pictures"`. Bake non-equivalent ramps as
  explicit picture maps. Reject reduced rate numerators divisible by 256
  on export to avoid ties-to-even vs ties-away sample ambiguity.
* `Source::ExrSequence` and `Source::Movie`: ingest verified returns, including
  signed `lin_rec709_scene` scanline HALF `A,B,G,R` with associated alpha
  and NONE/ZIPS/ZIP compression. Blood Motion currently accepts EXR stills
  rather than EXR sequences as inputs.
* Honor `cICP`/`iCCP` before converting other profiles, especially BT.709
  transfer in 16-bit linear-engine PNG proofs (`cICP=1,1,0,1`).

## Measured gates

### Uncached 1080p sequence parity

Release EEVEE, 1920×1080, one sample, `BAKU_FRAME_STORE` unset. Same
`crates/ba-commands/examples/sequence_1080p.rs` built against `dev` at
`b73dda8` and the candidate. Alternate order AB/BA over 15 pairs, one
GPU owner at a time. Each invocation warms two frames then times the full
`render.sequence` dispatch of eight frames (two chunks of four) into a fresh
directory. Decode and compare all pixels outside the timer.

| Median ms/frame | `dev` | PR |
|---|---:|---:|
| End-to-end | 98.57 | 95.61 |
| Outside native chunks (wall minus reported chunk times) | 11.82 | 5.51 |

All 240 measured rasters matched. The candidate was faster in 13/15
pairs; median paired difference −2.95 ms/frame. This is an opt-in
measurement with no wall-clock assertion.

To reproduce, copy the same example into the baseline source tree, build
each binary with `cargo build --release --locked -p ba-commands --features
script --example sequence_1080p`, and pass each invocation its own empty
output directory. Compare the `SEQUENCE_1080P` JSON records by pair.

### CPU editing benchmark

Linux x86-64, Rust 1.100.1, optimized binaries, `nice -n 19`, local NVMe
(ext4). Builds capped at 5 Cargo jobs. Timers exclude compilation
but include checks, file I/O and publication. Each fast run starts in a fresh
directory. This is a workload-specific gate, not a prediction for an arbitrary
feature-length master.

**After review and interop, `ba-edit-fast --check`: 1.509 s, $0, CPU only.**
Audio 131.46 ms, picture 88.58 ms, history and relocation 397.92 ms.
The 3 s limit includes durability barriers. An earlier run on the same
shared disk passed the content checks but missed that limit at 6.369 s;
a diagnostic trace under load measured 76 ms per `fsync` on average.
The successful run and the 720p study below used CPUs 8–15 and a fresh
project on the same filesystem.

| Pre-review `ba-edit-fast --check` (CPUs 24–31) | Total ms | Audio ms | Picture ms | History + relocation ms |
|---|---:|---:|---:|---:|
| 1 | 1,630.98 | 109.03 | 83.94 | 496.70 |
| 2 | 1,871.07 | 112.98 | 159.05 | 495.36 |
| 3 | 1,828.60 | 114.57 | 97.77 | 577.41 |
| 4 | 2,201.60 | 143.14 | 89.67 | 704.73 |
| 5 | 2,269.82 | 125.43 | 123.58 | 768.00 |

**Pre-review baseline on 0.6.1: 5/5 passed, median 1.871 s, worst 2.270 s, $0,
zero GPU.** An earlier five-run series on `c2d5570` measured 1.272 s
median, 1.297 s worst. Shared-host scheduling and storage latency vary.
A development run after adding the history fixture took 3.426 s. The two isolated cold
source producers now run concurrently, held frames reuse encoder input
planes, and disposable derivative caches get atomic replacement plus read
verification instead of device flushes. Original blobs, source receipts,
history and published outputs keep their durability barriers.
An additional cold run during workspace testing used **30,484 KiB peak
RSS** and passed in **2.185 s** (`/usr/bin/time`).

The assembly oracle checks 1,088 frames, 68 beats, 17 bars, 2,176,000 samples,
12-frame handles, joins, ramp/hold/reverse, 4,802 fractional positions and
planted drift. The native 160×90 film is 88 frames/176,000 samples. The MP4
oracle follows `stco/stsc/stsz` into `mdat` and compares actual sample bytes:

* +20% pass: +1.583625 dB, steady keyed attenuation −6.000 dB, only PCM
  `[24000,48000)` remixed, all 88 picture packets preserved. Exact AAC edit
  and zero measured acoustic lag. Shot swap: only `[50,58)` encoded, other
  80 video packets and the complete AAC print preserved. Decoded slow ramp,
  seven-frame blink `[73,80)` and silent black `[82,88)` checked.
  In a second 160-frame CLI fixture changing only the blink re-encoded
  `[48,96)`, kept every PCM block and the AAC print, and an undo recovered
  the byte-identical original MP4.
* 50→50 hits in **both** directions, then 3 empty and 6 corrupt source PNGs
  → 41 verified hits, exactly 9 fills in `3086..=3088` and `3092..=3097`,
  no downstream re-encode. CPU-generated numbered plates replace only the
  Cycles callback in this timed fixture.
* Two scene registrations, changed artwork, old take still pinned, independent
  `main`/`phone-cut`, 11 ordered revisions. The bookmark journal record was
  **1,503 bytes**. Moved and reopened the project, disconnected `media/`,
  undid twice, redid twice, restored and undid the restore. Reconnected the
  bin and checked the image atlas and eight audio peak levels.
  A separate CLI trial imported a **64 MiB** opaque reference, removed its
  original and took `media/` offline *before* saving. The named bookmark
  grew `history/` by **979 bytes** (978-byte record + replay index). After
  undo, redo and restore the original blob retained the exact inode, length,
  modification time, link count and verified BLAKE3.

| `ba-edit-fast --latency`, 20 fresh 1280×720 projects | p50 ms | p95 ms |
|---|---:|---:|
| Cold 48-frame SDR master | 206.84 | 607.95 |
| Warm +20% stem, zero picture encodes | 126.93 | **204.01** |
| Warm 24-frame replacement, zero audio encodes | 195.56 | **272.39** |

The 720p study uses two seconds of generated cards/slugs, not new 3D work.
Nearest-rank percentiles. Each warm timer starts before the revision-checked
write and ends after complete container decode and publication. The p95
limits in `--latency` (audio <1 s, picture <2 s) apply only to this opt-in
benchmark, never to `cargo test` or the edit properties.

### Independent checks

* `ffprobe` is a test oracle, never a build dependency. At 24 fps, five
  frames played **10,000** AAC samples, ten frames **20,000** in **each**
  of SDR, HDR10 Main10, web and phone (16 and 32 samples past the last
  whole millisecond, respectively). At 240 frames SDR played **480,000**.
  At 24000/1001, 13 frames played **26,026**; at
  30000/1001, seven Main10 frames **11,211**. All start at zero; an impulse
  at sample 4,200 decoded there. A 25-frame four-profile generation played
  exactly **50,000** samples per file with the same AAC packet hashes.
  For a final four-sample crest `[-0.8,+0.8,+0.8,-0.8]` in a 48,000-sample
  presentation, independent decoded true peak changed from +1.713 dBTP
  before the fix to **−2.004 dBTP** after it (native −2.189 dBTP, linked
  attenuation 3.719 dB). Duration stayed exactly 48,000 samples.
  Additional integration tests rejected stale promotion, repaired a damaged
  GOP alone and reproduced the original movie byte-for-byte after relocation,
  grading, remastering, deleting inputs/caches and restoring a bookmark.
* MCP stdio `initialize` and default `tools/list` compared byte-for-byte to
  an isolated build of `origin/dev` `b73dda8`. 42 tools, 49,957 listing
  bytes including the JSON-RPC envelope and newline, SHA-256
  `c30c206a29ab135c11110d8bfd0f6bc72f010a69fb875d24d869989c1506d7de`.
  The identical byte stream guarantees **+0 default tokens** for any fixed
  tokenizer. `--edit` only: 43 tools, 50,650 bytes (+693 bytes).
* The `handle_frame` source slice through the next handler declaration is
  byte-identical to `origin/dev`, SHA-256
  `dcd49b1de57575c551c24ca4b89606cd9f088f22c218cc3031e8955ea60a508d`.
  `verified_sequence::still_microbenchmark` exercises **1,000 actual 16×16
  Cycles CPU stills per policy** after warm-up, plus a structural guard and
  test-only hash/freeze counters. Timing noise is separate from cache work.
* No Blender source/patch changes. Private Linux FFmpeg 8.1 SDK: 45 exports,
  **40,711,584 bytes** before package compression. `ba` has no link-time
  dependency on that library or on Blender. Windows checks cover compilation
  and lints, not runtime codec certification.

Reproduce the CPU gates with `tools/test-edit.sh --latency`, then, with
`BA_CYCLES_WORKER` pointing to `ba-cycles-worker`, `cargo test --release
-p ba-commands --features script --test verified_sequence` and the same
command followed by `-- --ignored --exact still_microbenchmark --nocapture`.
The actual GPU case is `verified_cycles_gpu` and must be scheduled separately.

The test-only commit `test: reproduce all 16 edit review findings before fixes`
records 17 failures, with separate PCM and AAC checks for the final crest.
The follow-up `test: reproduce sparse repair drift through View Layer shader attributes`
reproduces the driver-free material bug in both `sequence_influence` and P-EDIT-5.
To rerun these groups with the SDKs and independent `ffprobe` available:

```sh
cargo test --locked -p ba-edit -p ba-daemon --no-fail-fast \
  --test project --test signal --test worker_build
cargo test --locked -p ba-commands --features script -p ba-frames -p ba-edit \
  --no-fail-fast --test sequence_influence --test recovery --test masters \
  -- --include-ignored --nocapture
```

The [edit properties and state machine](tear/PROPERTIES.md) run under
`cargo test --manifest-path tear/Cargo.toml --locked` with the same SDKs.
Use `--test pbt_edit --test mbt_edit` for just these suites. They compare
real CPU renders, waveforms, packet tables and decoded frame IDs against
fresh renders or independent models. There are no speed assertions in the
edit properties; the fast benchmark owns the performance gate.

### Review checklist and limits

* Rust build/test inputs: `origin/dev` `b73dda8` (Baku 0.6.1), matching Blender SDK patch
  `76f0ff8cf1d04bea81b08253a872a53c88c5a5c76db5e0cf8a86b573130988df`.
  `cargo fmt --all -- --check`, `tools/check-old-name.sh`,
  `cargo clippy --locked --workspace --all-targets -- -D warnings` and
  the same Clippy invocation with `--target x86_64-pc-windows-gnu` pass.
  The separate locked Tear suite runs 86 tests, including 12 edit properties
  and a seeded model with fixed coverage traces. Both new targets pass strict
  native and Windows GNU Clippy. No Blender patch,
  new interpreter or FilmCraft dependency. A staged Linux prefix containing
  only `bin/ba` and `lib/edit/libba_media.so` built and indexed the four
  example profiles with no library-path override.
* A separate headless Rust host, depending directly on `ba-edit` and
  enabling `serde_json/preserve_order`, reopened a project authored by the
  CLI at revision 6. Without Blender or the codec bundle it read the six
  deltas, a frame window and 8,192 stereo sample frames. The sample clock
  advanced from picture 10 to 14 with three missed presentations. The
  executable linked only the system runtime (`libgcc_s`, `libm`, `libc`).
* Real CPU still measurements, policy off/on: p50 **732/739 μs**, p95
  **1,778/2,108 μs**. Both 1,000-call runs made **0 cache hash calls, 0
  sequence freezes** and never created a frame store. These are actual
  still-render timings on a shared host; no inference from their difference
  is needed to establish the zero-hashing property.
* Native CPU Cycles: seven animated frames, 0 renders to restore a truncated
  user copy, then only 3 renders after damaging the actual cache blobs at
  1, 2 and 5. The two calls rendered `[1,2]` and `[5,5]` inclusive, and the
  canonical pixels matched the originals. Changing the samples invalidated
  all seven. Imported Blender's real `.blend` exact save, deleted it and
  moved the original plates away. Editor→sequence and sequence→editor both
  gave 7/7 verified hits; a fresh store was refilled from the project.
* Frame-list verification (CPU): 62 `ba-edit`/`ba-frames` tests including
  native codecs, five `sequence_influence` tests and all four CPU
  `verified_sequence` cases passed. Both the driver and driver-free View
  Layer material actually repaired one frame, hit two at stride 2, and
  matched a fresh store. Editing the scene's own step or end changed the
  raster and forced new renders.
* Prior to the frame-list change, **Cycles OptiX**, one team GPU token, 2.41 s in the
  test harness excluding queue time. Actual render counts were **7 → 0 → 3 → 0 → 7**:
  cold, rematerialize, two sparse repair runs, editor-refilled store, changed
  samples. Canonical pixels matched after repair. Both directions of
  `render.sequence` ↔ `Project::build` gave 7/7 hits. No render warnings.
  The token was released when the test exited.

The earlier workspace run on base `75485a1` passed **1,172 tests with 0 failures**; 47 tests
are normally ignored, including the separate native and device probes above.
All 17 previously failing regressions passed across the workspace and
the separate release codec/master run.
The no-interpreter gate compiles the whole workspace, including the legacy
test targets. Thirteen existing tests directly launch `python3` or pass
Python source to stock Blender; their execution is excluded under the
Rust/shell-only instruction. None of those legacy tests was modified.
These are the exact runtime filters (in addition to ordinary `#[ignore]`):

```sh
cargo test --locked --workspace --no-fail-fast -- \
  --skip a_daemon_whose_leader_exited_with_threads_running_is_alive \
  --skip animated_writes_hold_until_a_frame_change_like_stock \
  --skip animation_edits_tag_like_stock \
  --skip a_gpu_free_session_keeps_the_scenes_cycles_device_as_stock_does \
  --skip enum_flag_properties_take_item_lists_as_stock_takes_sets \
  --skip handles_across_depsgraph_calls_match_stock_and_freed_evaluated_data_says_what_freed_it \
  --skip image_save_writes_as_stock_save_render \
  --skip matrix_normalize_matches_stock \
  --skip movies_load_and_render_as_stock_blender_does \
  --skip keyed_render_settings_match_stock_blender \
  --skip rs06_bmesh_selection_matches_stock \
  --skip session_save_writes_what_stock_blender_writes \
  --skip sparse_graph_matches_fresh_full_evaluation
```
