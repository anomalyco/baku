# Render-worker validation

Tested in the isolated Linux checkout on `feat/iroh-render-workers`, based on
`origin/dev` `a70b171967cf087b148e16bc48b0df445c7e36f3`. Rust 1.100.1
(x86_64 Linux), local Blender 5.3 runtime from the 0.6.0 install. The installed
library was used read-only. All runtime, state, configuration, GPU admission
and test output paths were private to this checkout. No system login service
was installed by a test.

## Scope

The default `ba` and `ba-daemon` release build includes `farm`. The operator
uses `ba worker`; the network stack is linked only into the daemon. No
`ba-spec` or MCP tool registration changes, new runtime binaries, shared
mounts or Blender patch changes. See [operator instructions](crates/ba-farm/README.md).

## Integration

- `cargo test --locked -p ba-farm`: 107 unit tests plus 10 real iroh loopback
  tests passed. The one ignored function is an in-sandbox sentinel, explicitly
  launched by the containment tests. These use real QUIC, not a mock socket.
  A deterministic CPU pixel source makes transport failure timing reproducible.
- The transport tests cover an unrelated TLS ID presenting the actual invite,
  wrong ALPN, concurrent redemption and replay, generation fencing, active
  revoke, ABI mismatch, CAS reuse across a reconnect, two workers plus home,
  a killed connection, pressure, cancellation and a correctly hashed but
  structurally invalid PNG. Trust tests cover expiry, durability, missing keys,
  corrupt records and unsafe files.
- `cargo test --locked -p ba-daemon --test farm_child`: a real contained
  `--render-child` and the home CPU lane produced the same canonical sequence
  frame and sheet tile. The actor retained its live digest, dirty state,
  filepath and snapshots. Adding an unpacked image refused the export with
  `asset_outside_root`. The sandbox tests also exercise network, file, process
  tree and inherited-descriptor isolation.
- `cargo test --locked -p ba-supervisor --features farm --lib farm::`: 43
  tests including idle-only residency, foreground demand, slot priority,
  status bounds, private generation lifetime, service definitions and
  rollback during publication.
- The CLI library, binary and `tasks_switch` suites passed (25, 15 and 11
  tests respectively), as did the six export tests and the daemon's
  `rs15_jobs_contract` and `gpu_free_render` integration tests.
- `cargo test --locked --manifest-path tear/Cargo.toml --test pbt_farm`
  exercises the real wire codec, chunk manifests and scheduler with generated
  traces. The property harness supports `PBT_SEED` and shrinking.
- `tools/farm-smoke.sh target/optimized/release --stress` uses three
  independent installations on loopback, signed invitations carried only via
  stdin, `tasks=false`, persisted grants and real Cycles CPU children. Two
  256×144, eight-sample, 24-frame sequences and a twelve-cell contact sheet
  completed through the existing commands. Each MP4 was checked with
  `ffprobe` for 24 frames and the home-muxed AAC track. The cold run transferred 890,940 input bytes;
  the warm run transferred 67,502 and reused 823,438 bytes across the two
  workers. These are bytes of the exact copies and descriptors, not a
  synthetic estimate. The script also held local foreground demand, sent
  SIGKILL to one trial's broker mid-lease (24/24 verified with one retry),
  resumed it using its private identity, cancelled a background job before
  publication, verified the old output survived, revoked a peer and
  confirmed a real scene with an external image rendered locally.

### Physical GPU gate

After the CPU and cross-compile gates, the precompiled
`farm::physical::serialized_optix_sequence` test ran on the Linux RTX 5090
under `team-gpu.sh 1`. It passed in **20.11 s**. The GPU-free editor sealed
the scene, then two paired endpoints used the production sandboxed launcher
and a single-device test mutex. A contained factory-scene probe had to
activate OptiX before the first credit. Both lanes rendered actual Cycles
PNGs at 256×144 and four samples. For frames −2, 0, 2, 4, 6, 8:

| Backend | Verified | Home | Worker | Retries | Input | Returned |
|---|---:|---:|---:|---:|---:|---:|
| OPTIX | 6/6 | 3 | 3 | 0 | 445,470 B | 53,412 B |
| CPU (same harness) | 6/6 | 3 | 3 | 0 | 445,470 B | 53,394 B |

Build the daemon first, set `BAKU_DAEMON_BIN` to its absolute path, then
use `cargo test --locked -p ba-daemon --lib farm::physical::serialized_cpu_sequence -- --ignored --exact`.
The corresponding `serialized_optix_sequence` test requires `BAKU_GPU=1`
and the outer GPU reservation. Both tests use an independent private admission
prefix; the CPU and OptiX runs never overlap.

## Lazy activation and release measurements

On a fresh private home, `strace -f -e socket,bind,connect,openat,clone,clone3`
of a GPU-free daemon through READY and idle shutdown found **0 INET sockets,
0 farm accesses**, only the normal AF_UNIX session listener, and 66 thread
creation syscalls on both dev and this branch. `ba --version` and each
unconfigured broker `--resume` opened no sockets, created no threads and
made no farm files.

The baseline came from `git archive` of the commit above. Both builds use
`cargo build --locked --release -p ba-cli -p ba-daemon`, the same Rust toolchain
and the same installed library. Sizes are measured on copies with `strip -s`.
The benchmark alternates A/B and B/A pairs after warming both executables.
It measures wall time to READY, the first tiny Cycles CPU frame in a new
daemon, and `/proc/<pid>/status` VmRSS. The same Rust harness compares actual
MCP `tools/list` response bytes, including their SHA-256.

Measured on the shared Ryzen 9 9950X3D Linux host under `nice -n 19`, with
both sides pinned to CPUs 4,8,12,14. No GPU, no mesh, default configuration.
The 160-pair daemon run used a 32×18, one-sample Cycles CPU frame:

| Measurement | dev p50 | farm p50 | dev p95 | farm p95 | p95 change |
|---|---:|---:|---:|---:|---:|
| Exec → READY, ms | 263.67 | 261.65 | 735.82 | 740.88 | +0.69% |
| First frame, ms | 4.23 | 3.88 | 82.88 | 15.71 | −81.04% |
| READY VmRSS, KiB | 306,970 | 308,634 | 308,300 | 309,628 | +0.43% |
| Post-frame VmRSS, KiB | 333,496 | 335,552 | 333,712 | 335,844 | +0.64% |

The three idle metrics stayed inside the 1% p95 budget in this run. Scheduling
noise is substantial: first-frame maxima were 170.13/120.32 ms, and the
median of the actual paired differences was −0.04 ms. This does not establish
a first-frame speedup. The release profile compacts generated schemas and
cold transport code, and elides verbose transport trace callsites.

The CLI probe in that 800-pair sample was noisy (0.47 vs 0.50 ms at p95).
After using the compile-time release string for bare version requests, a
separate **10,000-pair** CLI run on the same CPU set measured 0.43/0.43 ms
at p50 (+0.39% before rounding) and 0.65/0.65 ms at p95 (+0.56%). The
daemon table is the earlier 160-pair sample, before the change to the
worker-only process-ID handoff. Absolute timing is machine and load dependent.

| Stripped Linux release | dev (bytes) | standard with farm (bytes) | delta |
|---|---:|---:|---:|
| `ba` | 6,220,984 | 5,192,120 | −1,028,864 |
| `ba-daemon` | 17,734,072 | 32,581,224 | +14,847,152 |
| Combined | 23,955,056 | 37,773,344 | +13,818,288 |

Both MCP response lines were **49,305 bytes**, byte-for-byte identical
(SHA-256 `46c5c3824e387cc521cbee438a00295579e6f471260c7e4cc03fe56df9e9d0c9`).
That is **+0 tokens**, without depending on a tokenizer.

The non-farm graph (`cargo tree --locked -e normal -p ba-cli -p ba-daemon
--no-default-features --features ba-daemon/script`) has the same package and
version set as dev. The normal CLI graph contains no iroh, Tokio, QUIC or TLS
stack. The normal daemon resolves one `iroh`/`iroh-base` 1.7.0, `iroh-tickets`
1.0.0, `iroh-blobs` 0.105.0 and `iroh-mdns-address-lookup` 0.6.1. The iroh
features are `tls-ring-ml-kem` and its `tls-ring` prerequisite. No public
blob service, port-mapping or default DNS publication.

## Build checks

From the repository root with the standalone Cycles worker available:

```sh
cargo fmt --all --check
cargo fmt --manifest-path tear/Cargo.toml --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy --locked --workspace --all-targets --features farm -- -D warnings
cargo clippy --locked --workspace --all-targets --exclude ba-farm --no-default-features --features ba-daemon/script -- -D warnings
cargo clippy --locked --workspace --all-targets --features farm --target x86_64-pc-windows-gnu -- -D warnings
bash tools/check-old-name.sh
rustc --edition 2024 -O tools/farm-idle.rs -o target/farm-idle
taskset -c 4,8,12,14 target/farm-idle target/baseline/target/release target/optimized/release --pairs 160 --cli-runs 800
taskset -c 4,8,12,14 target/farm-idle target/baseline/target/release target/optimized/release --pairs 1 --cli-runs 10000
```

The cross-target build used LLVM-MinGW 20261104 and the Rust GNU Windows
target. All format, strict Clippy and old-name checks above passed, including
the Windows GNU check with the transport disabled. Cross-Clippy checks
compilation, not Windows execution. The stock
configuration without farm in the dependency comparison keeps `script` on
as it was on dev. The corresponding normal Linux dependency set contains
136 unique names/versions, identical to dev.

## Subsequent validation

This document records the initial Linux milestone. See
[CROSS-OS-VALIDATION.md](CROSS-OS-VALIDATION.md) for the v0.6.1 rebase,
native platform checks and live OptiX/Metal runs. Direct-LAN measurements
do not establish private-relay performance, NAT path-change recovery or
speedup on arbitrary workloads. External asset bundles and automatic
live-actor reattachment after broker death remain outside this slice.
