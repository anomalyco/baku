# baku_client

Standalone, zero-UI, pure-binary Blood transport and codec package for Baku
sessions and farm brokers (`BKU2` + `BKU1` / `baku.bin-rpc/1`). It has **zero**
dependencies on any UI, windowing, HUD, Metal, or image toolkit — its only
dependencies are `std` and `bku2_scm.c` (`AF_UNIX`, `poll()`, `SCM_RIGHTS`
shared-memory `RegionFd` & `PoolSlot`).

All wire protocols are packed, little-endian binary with zero JSON on the wire.

## Importing `baku_client` in any Blood workspace

Add `bindings/blood/baku_client` (or the relative path to your checkout) to
your `workspace.blood` `members` and declare the dependency in your consumer
`package.blood`:

```blood
// workspace.blood
Workspace {
    members: ["bindings/blood/baku_client", "my_app"]
    default: ["my_app"]
}

// my_app/package.blood
Package {
    name: "my_app"
    entry: "my_app.main"
    deps: [
        Dep { name: "baku_client", caps: [.Net, .Fs, .Clock, .Env], allow_ffi: true }
    ]
    ffi: .Some { value: Ffi {} }
}
```

## Typed EXR plate client (`baku.bin-rpc/1` / `BKU1`)

`plate_client.blood` provides `PlateClient`, `PlateTracker`, and `coalesce_runs`
for Bloodshot and other Blood tools that query session freshness and materialize
cached `OPEN_EXR`, `OPEN_EXR_MULTILAYER`, or `PNG` plates over local `AF_UNIX`
or remote QUIC farm peers (via the local broker's 32-byte `.cap` + flag `2`):

| Request op | Reply op | Method | Purpose |
|---|---|---|---|
| `0x0f` | `0x8f` | `PlateClient.session_info` | `session_id`, `pid`, `producer_generation`, `scene`, `filepath`, `dirty`, optional `sequence_digest` |
| `0x10` | `0x90` | `PlateClient.render_frame` | Single-frame `PNG` / `OPEN_EXR` / `OPEN_EXR_MULTILAYER` render with receipt validation |
| `0x1a` | `0x9a` | `PlateClient.render_sequence` | Contiguous (`start`/`end`/`step`) or sparse (`frames`) batch render with `cached_count`, `rendered_count`, and `sequence_digest` |

`0x81` empty heartbeat replies are skipped automatically (resetting the
per-frame `poll()` silence timeout), and `0x80` error replies map cleanly into
`PlateError.Remote { code: ErrorCode, raw_code, message, fix_hint }`.

```blood
namespace my_plates

pub fn fetch_missing(session: str, needed: [i32], mut tracker: baku_client.PlateTracker) -> u8 {
    provide { baku_client.SceneSocket, std.os.Libc, std.sys.Host } {
        let root = baku_client.runtime_dir()
        let .Ok(client) = try baku_client.PlateClient.discover(root, session) else { return 1 }

        // Tier 1: cheap O(1) (pid, producer_generation) fence check (no save/hash).
        if !tracker.can_skip_poll() {
            let .Ok(info) = try client.session_info(false, .Some("HeroCam")) else { return 2 }
            if tracker.observe(info) == .NeedDigest {
                // Tier 2: content-addressed sequence_digest (undo and restarts hit cache).
                let .Ok(full) = try client.session_info(true, .Some("HeroCam")) else { return 3 }
                let state = tracker.observe(full)
                if state == .Fresh || state == .DigestHit { return 0 }
            }
        }

        // Coalesce sparse timeline misses into contiguous render.sequence batches.
        let base = baku_client.RenderSequenceReq {
            file_format: .OpenExrMultilayer,
            camera: .Some("HeroCam"),
            passes: ["beauty", "depth"],
            use_cache: true,
        }
        for run in baku_client.coalesce_runs(needed) {
            let .Ok(receipt) = try client.render_sequence(run.to_sequence_req(base)) else { return 4 }
            tracker.mark_cached(receipt.sequence_digest)
        }
        0
    }
}
```

When paired with a live `Bku2Client` subscription, forward each `Bku2Event` to
`tracker.on_bku2_event(ev)` (and call `tracker.invalidate_watch()` on socket
drop) for zero-poll interactive scrubbing.

## Live studio and viewport client (`BKU2`)

```blood
namespace my_app

pub fn main() -> u8 {
    provide { baku_client.SceneSocket, std.os.Libc, std.sys.Host } {
        let root = baku_client.runtime_dir()
        let now = std.sys.Clock.now()
        let perf = baku_client.PerfRing {}
        perf.init(root, "my-session", std.sys.Process.pid(), now, true)

        let client = baku_client.Bku2Client {}
        defer client.close()
        if !client.connect_discovered(root, "my-session", now) { return 1 }
        client.subscribe_scene_and_list("my-session", mut perf, now)

        let events: Vec<baku_client.Bku2Event> = []
        for _tick in 0..60u64 {
            let _ = client.poll_ready(16)
            events.clear()
            if !client.poll_events(true, mut events, mut perf, std.sys.Clock.now()) {
                // Non-destructive drop_socket() keeps resident .bmot & BSG1 caches warm while offline.
                break
            }
            for ev in events {
                match ev {
                    .SceneUpdated => std.sys.Stdio.println("meshes=${client.mesh_records.len()} clips=${client.clip_chunks.len()}")
                    .Panel { page } => std.sys.Stdio.println("controls=${page.controls.len()} studio=${page.is_studio()}")
                    .CyclesRaster { width, height, .. } => std.sys.Stdio.println("cycles=${width}x${height}")
                    _ => ()
                }
            }
        }
        let _ = perf.flush(baku_client.PERF_TRIG_SHUTDOWN, 0, std.sys.Clock.now())
        0
    }
}
```

## Modules

- `plate_client.blood` — Pure-binary `baku.bin-rpc/1` (`BKU1`) typed
  `PlateClient` (`0x0f`/`0x8f` `SessionInfo`, `0x10`/`0x90` `RenderFrame`,
  `0x1a`/`0x9a` `RenderSequence`), `ErrorCode` / `PlateError`, `poll()`-based
  `AF_UNIX` transport with heartbeat skipping and configurable timeout,
  two-tier `PlateTracker` (`(pid, producer_generation)` + `sequence_digest` +
  `BKU2` watch push invalidation), and `coalesce_runs` / `coalesce_runs_step`
  (mirroring `ba_frames::runs()`).
- `bku2.blood` + `bku2_scm.c` — 8-frame `BKU2` priority-chunked binary mux
  (`Hello`, `Control`, `State`, `GetBlobs`, `BlobData`, `Ephemeral`, `Action`,
  `Reply`), persistent `<session>.sock` and `farm/{watch,control}.sock`
  connections, `SCM_RIGHTS` `mmap` `RegionFd` & `PoolSlot` zero-copy slices,
  `poll()` wakeup (`poll_ready`), non-destructive `drop_socket()` +
  auto-reconnect, session discovery (`discover_registrations`,
  `discover_session`), and `BKU1` `Rpc` fallback.
- `ext_v2.blood` — Packed binary `ba-ext` v2 codecs (`BLV2`, `BPN2`, `BOV1`,
  `BEV2`, `BVE1`).
- `qoi.blood` — Pure-Blood lossless `QOI` (`"qoif"` v1.0) RGBA8 encoder and
  decoder with SIMD run scanning and 64-bit SWAR diff/luma coding.
- `bmot_lru.blood` — Generational `SlotHandle { index, gen }`, `BSG1` mesh slab
  validator & `BsgSlabCache` LRU, and 96-frame `.bmot` v1 binary motion codec,
  FK bone-palette evaluator, joint-handle projector, and `BmotCache` LRU.
- `perf_ring.blood` — Zero-JSON `BPRF` v1 `.bperf` 64-byte batch header and
  64-byte `PerfSpan` 65,536-entry flight recorder ring with 5s anomaly dumps.
- `wire_studio.blood` — Canonical `baku.panel/1`, `baku.overlay/1`,
  `KeyAuthor` (`0 = Animator`, `1 = Agent`) `AnimTimeline`, `WireReader`,
  `WireValue`, `SceneDelta`, and `PackHeader` binary codecs.
- `client_tests.blood`, `plate_tests.blood` — Standalone native unit and
  in-process `AF_UNIX` `socketpair` round-trip tests.

## Standalone tests

`baku_client` builds and tests independently with Blood `0.0.23`:

```sh
cd bindings/blood/baku_client
blood load .
blood check
blood test --engine native --show-output
```