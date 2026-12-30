# Blood Rewrite Parity — Black-Box Tear Suite (`tear/blackbox`)

`tear/blackbox` (`ba-tear-blackbox`) is a standalone, implementation-agnostic Tear PBT/MBT
workspace with **zero internal Baku crate dependencies** (no `ba-*`, no `ufbx-write`, no local
`path` dependencies, and no `test-hooks` imports). It exercises only `BA_TEAR_BIN_DIR/ba` and
`BA_TEAR_BIN_DIR/ba-daemon` across external boundaries — CLI invocations, Blood 0.0.26 scripts,
v6 length-prefixed Unix-socket RPC, `BKU1`/`BKU2` binary RPC, MCP stdio JSON-RPC, multi-process
loopback farm clusters (`--farm-home` + `--farm-worker`), OS signals/restarts, filesystem
outputs (`.blend`, `.png`, `.exr`, `.glb`/`.gltf`, `.fbx`, `.obj`, `.stl`, `.ply`, `.usda`,
`.wav`, `.mp4`, `BAMESH01`, `BFLUID01`, `BSNOW002`, `BCLOTH01`, `RN03`, `BASIMSRC`), and a
loopback `127.0.0.1` HTTP/1.1 stand-in server — so the exact same suite runs unchanged against
Rust binaries today and pure-Blood binaries tomorrow.

## Running Against Any `ba` / `ba-daemon` Binary Directory

```bash
# Full GPU-free suite (PBT/integration + multi-process farm + 27 CPU MBT models)
BA_TEAR_BIN_DIR=/path/to/blood/bin tear/run-blackbox.sh
# Equivalent flag form (or via tear/check.sh):
tear/run-blackbox.sh --bin-dir /path/to/blood/bin
tear/check.sh --blackbox --bin-dir /path/to/blood/bin

# Include zero-cost loopback cloud-broker HTTP stand-in tests ($0.00/hr; see Cloud Mock note)
tear/run-blackbox.sh --bin-dir /path/to/bin --cloud-bin-dir /path/to/cloud-mock-bin

# GPU subset (serial, --test-threads=1, acquires one machine-wide GPU slot via flock)
tear/run-blackbox.sh --bin-dir /path/to/bin --gpu
tear/run-blackbox.sh --bin-dir /path/to/bin --cloud-bin-dir /path/to/cloud-mock-bin --gpu

# Single track, PBT-only, MBT-only, or deeper PBT/MBT budgets
tear/run-blackbox.sh --bin-dir /path/to/bin --track t04_snapshots_mvcc
tear/run-blackbox.sh --bin-dir /path/to/bin --pbt-only
tear/run-blackbox.sh --bin-dir /path/to/bin --mbt-only --mbt-runs 20 --mbt-time 10m
BA_TEAR_PBT_SCALE=3 tear/run-blackbox.sh --bin-dir /path/to/bin

# Negative verification: confirm every MBT model catches its declared --plant-bug fault
tear/run-blackbox.sh --bin-dir /path/to/bin --cloud-bin-dir /path/to/cloud-mock-bin --plant-bug-check
tear/run-blackbox.sh --bin-dir /path/to/bin --gpu --plant-bug-check
```

Companion tools are auto-discovered relative to a staged prefix (`<bin>/../lib/cycles/ba-cycles-worker`,
`<bin>/../lib/edit/libba_media.{so,dylib}`, `<bin>/../bindings/blood`, and `<bin>/../lib/libba_ffi.{so,dylib}`
for dynamic Blood host builds), or overridden via environment variables:

| Variable | Purpose |
|---|---|
| `BA_TEAR_BIN_DIR` | Required directory containing executable `ba` and `ba-daemon` (or pass `--bin-dir`). |
| `BA_TEAR_CLOUD_BIN_DIR` | Optional directory with a `ba` honoring `BAKU_FARM_MOCK_HTTP` (for `cloud_mock_*` and `bb_t25_cloud_pool`). |
| `BA_CYCLES_WORKER` / `BA_TEAR_CYCLES_WORKER` | Optional standalone `ba-cycles-worker` (and sibling `colormanagement/config.ocio`). |
| `BAKU_EDIT_LIB_DIR` / `BA_TEAR_EDIT_LIB_DIR` | Optional absolute directory containing `libba_media.{so,dylib}`. |
| `BLOOD` / `BA_TEAR_BLOOD_BIN` | Blood 0.0.26 compiler (defaults to `~/.local/share/blood-0.0.26/blood`, else `PATH`). |
| `BAKU_BLOOD_SDK` / `BA_TEAR_BLOOD_SDK` | Optional `bindings/blood` SDK directory override. |
| `BA_TEAR_TMPDIR` / `TMPDIR` | Sandbox root on a local filesystem (falls back to `/tmp/bb-<uid>` only for tiny socket roots when > 64 bytes). |
| `BA_TEAR_BB_TARGET_DIR` | Optional Cargo target directory for `tear/blackbox` (keeps it separate from the engine build). |
| `BA_TEAR_ALLOW_MISSING_OPTIONAL=1` | Skip (instead of failing) tests needing `ba-cycles-worker` or `libba_media` when absent. |
| `BA_TEAR_PBT_SCALE` | Multiplier for each `bb_property` default run count (`PBT_MAX_RUNS`, `PBT_SEED`, `PBT_REPLAY` also work). |

### Dependency-Purity Guarantee

Both `tear/run-blackbox.sh` and `t00_harness_self_check::p_bb_00_1_zero_internal_baku_crate_dependencies`
parse `tear/blackbox/Cargo.toml` and `tear/blackbox/Cargo.lock` and fail if any package other
than `ba-tear-blackbox` starts with `ba-`, equals `ufbx-write`, or uses a local `path` source.
`tear/blackbox/Cargo.lock` resolves 99 external/root packages and **0** internal Baku crates.
`tear/Cargo.toml` excludes `blackbox` so the two workspaces stay completely independent.

### Cloud-Mock HTTP Stand-In Note (`$0.00/hr`)

Stock release `ba` enforces public HTTPS on port 443 with a pinned public-IP resolver
(`crates/ba-cli/src/cloud/http.rs:28-160`) and gates the loopback-only `BAKU_FARM_MOCK_HTTP`
redirect behind `#[cfg(feature = "test-hooks")]` (`http.rs:208,289`, `cloud.rs:710`,
`pool.rs:1100`). To preserve that production SSRF boundary while still running real end-to-end
cloud-broker tests against a local `127.0.0.1` HTTP server with zero live provider calls:

- **Tier A (unignored, stock release `ba`):** provider registry CRUD, SSRF/origin/reserved-TLD
  rejection, validation, ledger tamper detection, `--dry-run` reservation math, and proving stock
  `ba` ignores `BAKU_FARM_MOCK_HTTP` and blocks `gateway.example.com` (0 mock hits, 0 live calls).
- **Tier B (`#[ignore = "cloud-mock"]`, `cloud_mock_*` + `bb_t25_cloud_pool`):** refuses to run
  unless the target `ba` (or its linked `libba_ffi`) contains the `BAKU_FARM_MOCK_HTTP` marker,
  uses only the dummy credential `baku-mock-key` and isolated roots, and spins up real loopback
  `ba worker join` pods via `MockHttpServer`. When rewriting the cloud client in Blood, provide
  the same loopback-only, dummy-key-gated, isolated-root `BAKU_FARM_MOCK_HTTP` seam in a test
  build (or dedicated flag) and pass it via `--cloud-bin-dir`.

### Sandbox & Process Isolation

Every `Sandbox` creates mode-`0700` private `HOME`, `XDG_*`, `BAKU_RUNTIME_DIR`,
`BAKU_STATE_DIR`, `TMPDIR`, `BLOOD_DB`, and `BLOOD_CACHE_DIR` directories; scrubs ambient
`BAKU_*`, `BA_*`, `BLOOD*`, `OCIO`, cloud-provider keys (`RUNPOD_*`, `SHADEFORM_*`, `HF_*`,
`HUGGINGFACE_*`, `AWS_*`), proxy vars, `DBUS_SESSION_BUS_ADDRESS`, and `DISPLAY`/`WAYLAND_DISPLAY`;
and on `Drop` (plus a detached `--trial-watchdog` on host `SIGKILL`) signals **only** PIDs
verified to hold a lock file inside that sandbox's `runtime_dir` (or carrying its exact
`BAKU_RUNTIME_DIR=` in `/proc/<pid>/environ`). Setting `BAKU_RUNTIME_DIR`/`XDG_CONFIG_HOME` also
prevents `ba-daemon` from installing user login services (`crates/ba-daemon/src/farm/admin.rs:382`).

---

## Baseline Repository Inventory (at `f2c49e82`)

Exact attribute counts across the repository prior to this migration:

- `crates/`: **4,867** tests (`3,586` inline `src/` + `1,281` in `crates/*/tests/`; `153` `#[ignore]`).
- `tear/tests/*.rs`: **1,151** tests (`846` `#[test]`/`#[tokio::test]` + `305` `#[tear_pbt::test]`; `71` `#[ignore]`) across 151 files (plus 10 helper tests in `tear/tests/support/`). Only **3** of 151 files had neither `ba_*` imports, `support/` coupling, nor nested `env!("CARGO")` calls (`blender_parity_corpus.rs`, `pbt_geonodes_gpu.rs`, `pbt_release.rs`).
- `tear/src/`: **16** registered `ba-tear` MBT models (14 GPU-free + 2 GPU-gated in `render.rs`), coupled to `ba-protocol`, `ba-spec`, `ba-supervisor`, `ba-farm` (`test-hooks`), `ba-imaging`, and `ba-test-support`.
- `blood/` + `bindings/blood/`: **109** existing Blood tests.
- Stale `"script.run"` references left behind after PR #522 removed the JS runtime: **11** files in `tear/src/`, **20** files in `tear/tests/`, and **40** files in `crates/*/tests/` (71 files total; a few are negative/comment references, most are broken legacy callers).

*(Note: per-track legacy columns below come from the 25-track domain audit; `4,789` crate + `1,184` tear = `5,973` audited slots, of which `4,814` (~80.6%) represent externally observable behaviors and `1,159` (~19.4%) are strictly internal Rust/WGSL/ABI/tooling tests. Minor delta vs raw `4,867` / `1,151` reflects shared `tear/tests/support/` tests and split files counted across adjacent tracks.)*

## 25-Track Migration Scoreboard

| Track | Module (`tests/` & `src/mbt/`) | New `#[test]` (CPU / GPU / Cloud / Known-Bug) | `bb_property` PBTs | MBT Models (`--plant-bug` name) | Property IDs | Legacy Audited (Crate / Tear) | Liftable / Internal-Only |
|---|---|---:|---:|---|---|---:|---:|
| T00 | `t00_harness_self_check` | 3 (3 / 0 / 0 / 0) | 0 | — (uses `FaultBinDir`) | `P-BB-00-1..3` | — | — |
| T01 | `t01_cli_frontdoor` | 19 (18 / 1 / 0 / 0) | 7 | `bb_t01_cli_config` (`mbb01_config_skip_set`), `bb_t01_cli_routing` (`mbb01_tasks_skip_needs`) | `P-BB-01-1..17`, `M-BB-01-1..2` | 320 / 79 | 339 / 60 |
| T02 | `t02_daemon_lifecycle` | 16 (15 / 1 / 0 / 0) | 5 | `bb_t02_daemon_lifecycle` (`drop-scene-mutation`) | `P-BB-02-1..15`, `M-BB-02-1` | 316 / 53 | 355 / 14 |
| T03 | `t03_session_checkpoint` | 15 (14 / 1 / 0 / 0) | 3 | `bb_t03_session_checkpoint` (`save-copy-moves-active-file`) | `P-BB-03-1..9`, `M-BB-03-1` | 143 / 11 | 141 / 13 |
| T04 | `t04_snapshots_mvcc` | 16 (15 / 1 / 0 / 0) | 4 | `bb_t04_snapshots` (`restore-skipped`), `bb_t04_snapshot_diff` (`edit-skipped`) | `P-BB-04-1..14`, `M-BB-04-1..2` | 46 / 31 | 50 / 27 |
| T05 | `t05_blood_run` | 16 (15 / 1 / 0 / 0) | 8 | `bb_t05_blood_run` (`rollback-and-reset-skip`) | `P-BB-05-1..23`, `M-BB-05-1` | 23 / 37 | 28 / 32 |
| T06 | `t06_scene_graph` | 16 (15 / 1 / 0 / 0) | 5 | `bb_t06_scene_graph` (`mbb06-skip-parent`) | `P-BB-06-1..11`, `M-BB-06-1` | 294 / 71 | 280 / 85 |
| T07 | `t07_mesh_geometry` | 16 (15 / 1 / 0 / 0) | 5 | `bb_t07_mesh_geometry` (`mbb07-skip-mesh-op`) | `P-BB-07-1..15`, `M-BB-07-1` | 527 / 215 | 622 / 120 |
| T08 | `t08_animation_rigs` | 13 (12 / 1 / 0 / 0) | 6 | `bb_t08_animation_rigs` (`anim-key-lock-bypass`) | `P-BB-08-1..16`, `M-BB-08-2` | 214 / 30 | 220 / 24 |
| T09 | `t09_materials_shaders` | 24 (22 / 2 / 0 / 0) | 9 | `bb_t09_materials_shaders` (`material-slot-orphans-users`) | `P-BB-09-1..21`, `M-BB-09-1` | 131 / 28 | 134 / 25 |
| T10 | `t10_linked_libraries` | 12 (11 / 1 / 0 / 0) | 7 | `bb_t10_linked_libraries` (`stale-receipt-blessed`) | `P-BB-10-1..14`, `M-BB-10-1` | 18 / 16 | 29 / 5 |
| T11 | `t11_lookdev_cameras` | 14 (13 / 1 / 0 / 0) | 6 | `bb_t11_lookdev_cameras` (`lint-baseline-ignored`) | `P-BB-11-1..14`, `M-BB-11-1` | 341 / 69 | 395 / 15 |
| T12 | `t12_rendering` | 16 (14 / 2 / 0 / 0) | 4 | `bb_t12_rendering` (`render-dims`) | `P-BB-12-1..14`, `M-BB-12-1` | 237 / 92 | 308 / 21 |
| T13 | `t13_import_export` | 14 (14 / 0 / 0 / 0) | 4 | `bb_t13_import_export` (`skip-roundtrip-check`) | `P-BB-13-1..11`, `M-BB-13-1` | 236 / 27 | 186 / 77 |
| T14 | `t14_video_audio_edit` | 15 (13 / 2 / 0 / 0) | 4 | `bb_t14_video_audio_edit` (`bb14-drop-mutation`) | `P-BB-14-1..13`, `M-BB-14-1` | 189 / 44 | 220 / 13 |
| T15 | `t15_physics_rigid` | 19 (12 / 7 / 0 / 0) | 8 | `bb_t15_physics_rigid` (`rigid_request_arg_corrupt`) | `P-BB-15-1..10`, `M-BB-15-1` | 51 / 31 | 54 / 28 |
| T16 | `t16_physics_fluid` | 14 (8 / 6 / 0 / 0) | 3 | `bb_t16_physics_fluid` (`fluid_seek_stride_hold`), `bb_t16_fluid_gpu` [GPU] (`fluid-live-freeze`) | `P-BB-16-1..13`, `M-BB-16-1..2` | 444 / 52 | 341 / 155 |
| T17 | `t17_physics_snow_weather` | 21 (12 / 8 / 0 / 1) | 4 | `bb_t17_physics_snow_weather` (`t17_snow_stale_frame_on_reopen`), `bb_t17_snow_gpu_solve` [GPU] (`t17_snow_stale_frame_on_reopen`) | `P-BB-17-1..13`, `M-BB-17-1` | 162 / 47 | 174 / 35 |
| T18 | `t18_physics_cloth_hair` | 16 (9 / 7 / 0 / 0) | 4 | `bb_t18_physics_cloth_hair` (`validation-mutates-scene`), `bb_t18_cloth_gpu` [GPU] (`cloth-gravity-inverted`) | `P-BB-18-1..16`, `M-BB-18-1..2` | 213 / 79 | 198 / 94 |
| T19 | `t19_extensions` | 13 (13 / 0 / 0 / 0) | 4 | `bb_t19_extensions` (`ext_state_drop_write`) | `P-BB-19-1..5`, `M-BB-19-1` | 139 / 4 | 34 / 109 |
| T20 | `t20_jobs_gpu_queue` | 14 (14 / 0 / 0 / 0) | 7 | `bb_t20_jobs_gpu_queue` (`job_name_swapped`) | `P-BB-20-1..14`, `M-BB-20-1` | 76 / 3 | 65 / 14 |
| T21 | `t21_mcp_rpc_watch` | 15 (14 / 1 / 0 / 0) | 4 | `bb_t21_mcp_rpc_watch` (`pooled-key-replay`) | `P-BB-21-1..10`, `M-BB-21-1` | 177 / 33 | 171 / 39 |
| T22 | `t22_farm_topology` | 15 (15 / 0 / 0 / 0) | 4 | `bb_t22_farm_topology` (`farm-revoke-keeps-grant`) | `P-BB-22-1..15`, `M-BB-22-1` | 216 / 35 | 210 / 41 |
| T23 | `t23_farm_scheduling` | 11 (10 / 0 / 0 / 1) | 5 | `bb_t23_farm_scheduling` (`ignore-foreground-lock`) | `P-BB-23-1..8`, `M-BB-23-1` | 142 / 44 | 128 / 58 |
| T24 | `t24_farm_cas_sync` | 15 (14 / 1 / 0 / 0) | 4 | `bb_t24_farm_cas_sync` (`partial-cas-visible`) | `P-BB-24-1..18`, `M-BB-24-1` | 86 / 39 | 77 / 48 |
| T25 | `t25_farm_cloud_broker` | 21 (11 / 1 / 9 / 0) | 5 | `bb_t25_cloud_registry` (`cloud-registry-stale-image`), `bb_t25_cloud_pool` [cloud-mock] (`cloud-forget-intent`) | `P-BB-25-1..11`, `M-BB-25-1..2` | 48 / 14 | 55 / 7 |
| **Total** | **26 test files + 25 MBT modules** | **399 (341 / 47 / 9 / 2)** | **129** | **31 (27 CPU + 1 cloud-mock + 3 GPU)** | **304 `P-BB-*` + 30 `M-BB-*`** | **4,789 / 1,184** | **4,814 / 1,159** |

*(Total executable black-box checks: **399** `#[test]` functions — containing **129** shrinkable
`tear-pbt` `bb_property` properties — plus **31** stateful `tear-host` MBT models = **430**
black-box test targets; `397` active `#[test]`s + `2` `#[ignore = "known-bug: ..."]` pins for
verified production defects.)*

---

## Consolidation & What Remains Internal-Only

### Removed in This PR (100% Dead or 100% Superseded)

| Removed File | Tests | Lines | Reason / Replacement |
|---|---:|---:|---|
| `tear/tests/mbt_bpy_native_parity.rs` | 11 | 494 | Dead since PR #522: runs `cargo test -p ba-native-script` and includes removed `studio.js`. Replaced by `t05_blood_run`, `t06_scene_graph`, `t07_mesh_geometry`. |
| `tear/tests/pbt_oblit_pr6.rs` | 3 | 820 | Dead since PR #522: runs `cargo test -p ba-commands --features script` (removed feature) for `script.run`. Replaced by `t05_blood_run`. |
| `tear/tests/pbt_shape_dsl.rs` | 6 | 207 | Dead since PR #522: runs `cargo test -p ba-native-script` (removed crate). Replaced by `t07_mesh_geometry`. |
| `crates/ba-cli/tests/daemon_beside_symlink.rs` | 1 | 104 | Unix-only (`#![cfg(unix)]`), 100% superseded by `t01_cli_frontdoor::p_bb_01_12_daemon_beside_symlink` (also covers sibling `libba_ffi` and `bindings/blood`). |
| **Total removed** | **21** | **1,625** | |

### Retained Deliberately (Do Not Delete Prematurely)

1. **Cross-platform (Windows-runnable) `crates/*/tests/`** such as `rs15_parse_error.rs`,
   `config_persist_socket.rs`, `session_watch.rs`, and `windows_paths.rs`: `tear/blackbox`
   currently targets Unix (`#[cfg(unix)]`: `UnixStream` + `flock` + POSIX signals); keep these until
   Windows `AF_UNIX`/`LockFileEx` support is added to `tear/blackbox` or the Rust crate is
   retired during the Blood rewrite.
2. **`#[path = "..."]`-included parity tracks** (`tear/tests/pbt_parity_track{4,5a,5b,6a,6b,7a,7b,8a,9a,10a,11}.rs`,
   `pbt_no_arbitrary_caps.rs`, `pbt_oblit_pr{3,4,5a,5b}.rs`, `mbt_core_mvcc_live.rs`,
   `mbt_native_e2e.rs`, `mbt_tandem_iroh_bku1.rs`, `pbt_ffi_{aovs_wake,motion_interop}.rs`,
   `pbt_scene_graph.rs`, `pbt_perf_mog.rs`): directly referenced by `crates/*/Cargo.toml` or
   `crates/ba-core/src/` to exercise private SDNA/lowering/cage-evaluator code.
3. **Truly internal-only tests (~1,159 across `crates/` and `tear/`):**
   - Low-level math, BVH/triangulation, SDNA block/pointer encoding, `ba-shape` kernel, WGSL
     solver internals (sparse snow tile paging/VRAM counters, fluid pressure/GFM/viscosity
     substeps, cloth/softbody raw layer APIs, hair Cosserat/CCD kernels).
   - Unwired/internal-only modules: `uv_layout` (4 tests), SVG importer (30 tests),
     `ba-core` `BCO1` `CoreBroker` pin/lease, `ba-bench` / `ba-chaos` / `ba-test-support` tooling,
     source-hygiene scans (`old_name.rs`, `canonical_names.rs`), and standalone `libba_ffi` C-ABI
     slot tests.
   - `test-hooks`-only deterministic fault-injection suites (e.g. `ba-farm` network-partition,
     relay-only, and sub-60s disconnect-grace hooks; `ba-commands` `file_rollback` crash hooks;
     `tear/src/cloud_farm.rs` and `tear/src/self_healing_mesh.rs` micro-dollar/in-process broker
     models).
4. **Remaining 140+ supersede candidates & stale `script.run` suites** (e.g.,
   `tear/tests/mbt_warm_incremental_session.rs`, `tear/tests/pbt_script.rs`,
   `tear/tests/pbt_scene.rs`, `tear/tests/pbt_mesh_buffers.rs`, `tear/tests/pbt_qa_views.rs`,
   `tear/tests/pbt_sculpt.rs`, `tear/tests/mbt_cli_native_route.rs`,
   `tear/tests/mbt_default_native_cli.rs`, `tear/tests/pbt_oblit_pr5c.rs`,
   `tear/src/{authoring,export,freestyle,frontdoors,jobs,lifecycle,lint,render,script,snapshots}.rs`,
   and `crates/ba-daemon/tests/*.rs` calling `script.run`): kept untouched here to avoid
   dropping any nuanced assertion (e.g. 10-round warm-session or pre-tagged `.blend` cases)
   until each corresponding Rust crate is replaced or individually audited for retirement.

### External-Surface Gaps to Close Before Retiring Remaining Rust Tests

- **Blood SDK authoring gaps:** no collection create/link/flag setters, no custom ID-property
  setter, no `matrix_parent_inverse` setter, no `set_material_slot_link("OBJECT")` (blocks
  persistent local material-slot overrides on linked-override objects in `T10`), only
  `TrackTo`/`CopyTransforms`/`ChildOf` constraints, no asset-tag/`catalog_id` setter, no
  compositor node-tree authoring beyond glare/color config, no `SurfaceWeather`/wiper fields,
  no `Curves` point readback, and no `RigidBodyWorld` authoring from Blood (`T15` uses the
  copied `tear/blackbox/fixtures/rigid.blend` fixture).
- **Orphaned / unwired surfaces:** `hair.solve` (`crates/ba-commands/src/native_physics_bake_ops/host.rs:211`)
  and `fluid.{solve,import_sequence,load_sequence_frame}` are not registered in `ba-spec`;
  `uv.export_layout` and SVG import are unwired; `ba update` hardcodes `https://anoma.ly` with
  `https_only(true)` and no loopback override for offline HTTP tests; `ba-farm` has no
  sub-1 GiB cache-budget knob or public disconnect-grace override.
- **Cloud-mock seam:** `BAKU_FARM_MOCK_HTTP` is gated on `test-hooks` in `ba-cli` (see above).

---

## Real Baku Bugs & Rust-vs-Blood Parity Divergences Discovered

Every item below was verified against source at `f2c49e82` (no assertions were weakened; two
active regressions are pinned as `#[ignore = "known-bug: ..."]` with their full assertions
intact):

1. **Rust vs pure-Blood `ba-daemon` Workbench GPU-free parity divergence**
   (`crates/ba-daemon/src/main.rs:249` vs `lib.rs:362` vs `engine_ops.rs:1404`,
   `crates/ba-commands/src/handlers/render.rs:268-276, 8127, 8242`):
   Rust `ba-daemon` calls `serve_with_gpu_mode` directly, skipping `serve_with_parking`'s
   `mark_daemon_process()`, so `render.frame` with `preset: "workbench"` succeeds on CPU when
   `BAKU_GPU=0`. Pure-Blood `ba-daemon` calls `mark_daemon_process()`, and `AllowCpuPreviewGuard`
   is only enabled on `BKU1` binary render entry points, so JSON-RPC `render.frame` with
   `preset: "workbench"` fails with `INVALID_STATE: BLENDER_WORKBENCH renders need the GPU`.
   Caught directly by running `bb_t10_linked_libraries` against `dist-blood/bin`.
2. **Farm render child rejects `OPEN_EXR` stills/frames** *(pinned: `t23_farm_scheduling::p_bb_23_1_remote_worker_open_exr`)*
   (`crates/ba-daemon/src/farm/child.rs:971-981` vs `crates/ba-commands/src/handlers/render.rs:4593`):
   `render.frame` advertises `PNG`, `OPEN_EXR`, and `OPEN_EXR_MULTILAYER` on the farm, and
   `render_farm_unit` emits EXR bytes, but `validate_frame` (called at lines 567, 684, 827)
   accepts only PNG `IHDR` signatures and fails with `"render did not return a PNG frame"`.
3. **`bake.snow` validation order and `INTERNAL_ERROR` on unpaired `region_min`** *(pinned: `t17_physics_snow_weather::p_bb_17_2_bake_snow_validation_order_and_region_error`)*
   (`crates/ba-commands/src/native_physics_bake_ops/snow_bake.rs:58, 230-235`):
   reads the cached frame before validating `maps` (returning `NOT_FOUND` instead of
   `VALIDATION_ERROR` on `maps: []` with an empty cache), and wraps `snow_export` validation
   errors (such as `region_min` without `region_max`) as `INTERNAL_ERROR`.
4. **Compact MCP `ba_status` `wait` sends unknown parameter `timeout_s`**
   (`crates/ba-mcp/src/compact.rs:776` vs `job.wait` spec `timeout_ms`):
   converts `timeout_ms` to `timeout_s`, which `job.wait` rejects.
5. **Blood `baku_client` `BKU2` constant drift**
   (`bindings/blood/baku_client/bku2.blood:434, 479-480` vs `crates/ba-ui-rpc/src/bku2.rs:35, 368-375`):
   `EPHEM_EXT_STATE = 3` and `EPHEM_EXT_OVERLAY = 4` collide with Rust `FarmWatchDelta = 3` and
   `LogTail = 4` (Rust uses `ExtState = 5`, `ExtOverlay = 6`); `BKU2_INITIAL_CREDIT` is 64 MiB
   vs Rust `DEFAULT_CREDIT_BYTES` 16 MiB.
6. **Cloud `Lease::finish` leaves an unheld `.use` lock file until `farm down`/`reconcile`**
   (`crates/ba-cli/src/cloud/pool.rs:1244-1248, 898`):
   `Lease::finish(&self)` calls `retire()` while `self` still holds the `<tag>.use` `File`
   `flock`, so `remove_unheld_use_lock` sees the lock held and skips unlinking until a later
   `prune_orphaned_use_locks` in `ba farm down` or `reconcile`.
7. **`ba run --views four_angles` fails without explicit `--columns`**
   (`crates/ba-cli/src/run_cmd.rs:74`, `crates/ba-commands/src/handlers/blood.rs:1767`,
   `crates/ba-ffi/src/engine/spatial_render.rs:1208`):
   `columns` defaults to `0`, which `render_frames_to_png_opts` rejects for multi-frame sheets
   with `BLENDER_ERROR: the frame list is empty, or lists several frames without a sheet layout`.
8. **Fluid overlay materialization errors return `INTERNAL_ERROR`**
   (`crates/ba-commands/src/handlers/blood.rs:1597-1606`):
   invalid/corrupt `.bfluid` files or out-of-range sequence start frames are mapped to
   `ErrorCode::InternalError` (with `retryable: true`) instead of `SCRIPT_ERROR`/`INVALID_STATE`.
9. **Spec / handler / CLI-help drift:**
   - `asset.export` (`crates/ba-spec/src/specs/asset.rs:11`): omits `"PLY"` from `EXPORT_FORMATS`
     (though `.ply` works by extension) and advertises `ALEMBIC` / `.usdc` / `.usdz` (refused with
     `INVALID_STATE`).
   - `job.list` (`crates/ba-commands/src/handlers/jobs.rs:129-136` vs `crates/ba-spec/src/specs/jobs.rs:4`):
     handler normalizes `"done"`/`"error"` aliases, but spec validation rejects them first.
   - `daemon.selftest` (`crates/ba-commands/src/handlers/jobs.rs:363`): `record_progress` updates
     `frames_done`/`total_frames` without updating `frame` (stays `0`).
   - `rigid.solve` (`crates/ba-spec/src/specs/rigid.rs:26, 68`): advertises `BULLET` and an
     example with `to_keyframes: false`, both refused on the native engine.
   - `ba fluid --help` vs `crates/ba-fluid-gpu/src/config.rs:477`: help reports default `200000`
     particles while `DEFAULT_PARTICLES` is `4_000_000`.
   - `bake.cycles` (`crates/ba-commands/src/native_physics_bake_ops/cycles_bake.rs:654`):
     silently downgrades `"device": "GPU"` to `"CPU"` when `BAKU_GPU=0` (unlike explicit
     `"CUDA"`/`"OPTIX"`, which fail with `INVALID_STATE` at line 1999).
   - `tools/farm-idle.rs:38, 739`: hardcodes `PROTOCOL_VERSION = 5` (current is `6`) and calls
     removed `script.run`.
   - `SIGTERM` & `BAKU_BLOOD` & `M-ALL-2` hints: Rust `ba-daemon` installs no `SIGTERM` handler
     (Blood `ba-daemon` handles `SIGINT`/`SIGTERM`/`SIGHUP` in `blood/ba-daemon/os_posix.c:253`);
     `blood/ba/blood_compile.blood:934` also reads `BAKU_BLOOD` (Rust reads `BLOOD`/`BA_BLOOD_BIN`);
     `s.lint()` (`crates/ba-ffi/src/engine/scene_ops.rs:424`) rejects overlay-only
     `s.sequence`/`s.vdb_smoke` scenes; several `VALIDATION_ERROR` messages (`config.set` empty,
     `program.run` missing selector/cache, `ext.v2.call` bad hex) omit the offending param key;
     `ba mcp` compact `tools/list` (`crates/ba-mcp/src/server.rs:585-587`) omits `--edit`/task tools (still callable by name);
     `s.snow`/`s.liquid`/`s.rigid` acquire `wgpu` directly without checking `BAKU_GPU=0`.
