# baku_client

Standalone, zero-UI Blood transport and binary codec package for Baku sessions
and farm brokers (`BKU2` + `BKU1`). It has **zero** dependencies on `pkg/ui`,
`deps/engine`, Metal, `pkg/image`, or `baku-ui` window/HUD state — its only
dependencies are `std` and `bku2_scm.c` (`AF_UNIX`, `poll()`, `SCM_RIGHTS`
shared-memory `RegionFd` & `PoolSlot`).

## Importing `baku_client` in any Blood workspace

Add `packages/baku_client` to your `workspace.blood` `members` and declare the
dependency in your consumer `package.blood`:

```blood
// workspace.blood
Workspace {
    members: ["packages/baku_client", "my_app"]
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

## Minimal standalone client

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

- `bku2.blood` + `bku2_scm.c` — 8-frame `BKU2` priority-chunked binary mux
  (`Hello`, `Control`, `State`, `GetBlobs`, `BlobData`, `Ephemeral`, `Action`,
  `Reply`), persistent `<session>.sock` and `farm/{watch,control}.sock`
  connections, `SCM_RIGHTS` `mmap` `RegionFd` & `PoolSlot` zero-copy slices,
  `poll()` wakeup (`poll_ready`), non-destructive `drop_socket()` +
  auto-reconnect, session discovery (`discover_registrations`,
  `discover_session`), and `BKU1` `Rpc` fallback.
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

## Standalone tests

`baku_client` builds and tests completely independently without `baku-ui`,
`pkg/ui`, or `deps/engine`:

```sh
cd apps/baku-ui/packages/baku_client
blood load .
blood test --engine native --show-output
```