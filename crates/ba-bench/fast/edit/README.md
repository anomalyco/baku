# edit-fast/1

A standalone Rust companion to `ba-bench`. No Blender, model, network,
GPU, interpreter or child processes in the timed binary. It **does** use
the same in-process CPU codecs and local-disk durability as an actual edit.
On a development build, set `BAKU_EDIT_LIB_DIR` to an absolute directory
containing the private codec bundle (see [setup](../../../../DESIGN-AND-BENCH.md)).

```sh
cargo build --locked --release -p ba-edit-fast
target/release/ba-edit-fast
target/release/ba-edit-fast --latency
```

Default invocation emits one JSON proof. The 3 s wall budget includes
fixture generation, isolated stores, actual disk writes, edits, encodes,
verification, publication, an independent MP4 packet/trim check and cleanup.
Wrong work, incorrect media, a missing capability, a picture edit ≥2 s,
an audio edit ≥1 s, or an over-budget total exits nonzero.

- `assembly.rs`: 1,088-frame/68-beat layout, handles, joins, ramps, cadence,
  fractional-rate oracles and intentionally bad edits.
- `main.rs`: 50 individually identifiable PNGs; the CPU provider replaces
  only the Cycles callback. Proves both orders of store access and recovery
  from 3 empty and 6 corrupt blobs. The short film exercises actual cached
  H.264 and AAC, pre-gain ducking, a 6/5 gain change, a cut swap, visible
  retime and eye blink, silent black, and a revision-pinned audio read.
- `oracle.rs`: read `stsc`, `stco`, `stsz` and `elst` independently from
  the three movies. Compare every unaffected packet, not just plan keys.
- `history.rs`: register two versions of a scene and artwork, branch a cut,
  pin a take, move the project and reopen it. With the media directory
  physically unavailable, undo twice, redo twice, restore a named snapshot
  and undo the restore. Check the scene and asset pins, ordered deltas,
  snapshot size, bin thumbnails and 48 kHz waveform pyramid. The two tiny
  `.blend` byte strings are registration fixtures; the real CPU/GPU test
  registers Blender's actual exact save and the rendered PNGs.
- `--latency`: separate 20-trial, 720p study. Each fresh project first gets
  a cold, 48-frame master. Each measured revision includes `apply` through
  full decode and promotion. Returns raw milliseconds plus p50/p95.

Run `tools/test-edit.sh` for the unit, native container and fast gates. The
Blender-backed counterpart is `ba-commands/tests/verified_sequence.rs`.

## Studio mix and cold-agent case

The default gate also executes both `ba edit help mix` operation batches on
a two-shot, three-WAV fixture. It checks the isolated bed channel (−18 dB,
sample-exact silence and fade), linked transient limiting, decoded −16 ±0.2
LUFS, ≤−1.5 dBTP, zero lag, and compares all 95 AAC and 24 unchanged picture
packets byte-for-byte after the retake. Tear P-EDIT-13 varies the waveforms.

For a separate **paid** cold discovery run (Linux, authenticated OpenCode CLI,
`jq`, `BAKU_EDIT_LIB_DIR` as above), from the repo root:

```sh
cargo build --locked --release -p ba-cli -p ba-edit-fast
BA_EVAL_MODEL=provider/model-a crates/ba-bench/fast/edit/cold-studio.sh
```

This creates a fresh directory with the compiled CLI, installed Baku skill
and `--studio-fixture` project. The only user message is the printed film
brief; there is no prescribed command sequence. The script retains the brief,
JSONL and project at the printed evidence path. It checks the tool transcript
for failures, Python, project deletion and external media tools, then runs
`--studio-check` against the project, journal, audio source and packet bytes.
