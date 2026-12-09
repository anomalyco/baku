# psychoscript in blender-agent: `script.run` (spike)

Status: on main and built by default: `script` is a default feature of `ba-daemon` (it turns on
`ba-commands/script`); psychoscript is pinned to dev commit aae9ce9 (anomalyco/psychoscript#258
merged) until a crates.io release has it. `cargo build -p ba-daemon --no-default-features` leaves
the VM out, and script.run then returns INVALID_STATE.

## What it is

`script.run {code, params?, timeout_ms?, max_heap_mb?, max_output_bytes?}` runs a
JavaScript program in [psychoscript](https://github.com/anomalyco/psychoscript) (MIT, a
confined, resumable bytecode VM in pure Rust) inside the daemon, next to the session. The
program sees:

- `ba`: one function per command, `await ba.<category>.<command>(params)`, built from the
  spec registry as plain objects (every command with a handler, minus `script.run` and
  `job.*`; a name that is not a command reads as `undefined`). A call goes through the
  same deprecated-name canonicalisation, schema validation, dirty tracking, GPU
  admission and handler as a socket request, without the socket, and returns a promise.
  Calls run in the order they are made, awaited or not, so an un-awaited call still runs;
  `.then` and `Promise.all` work. A failing command rejects with an `Error`
  (`"<command>: <message>"`) with `code`, `retryable`, `fix_hint`, `details` and
  `command` fields; a failure nobody awaits does not stop the program but is reported in
  `first_error`.
- No Python: `python.exec`, `python.run_file` and `ops.call` of the operators that run
  Python files or text blocks (`script.python_file_run`, `script.execute_preset`,
  `text.run_script`) fail with `INVALID_STATE`: scripts replace Python, so needing it
  means a command is missing. Each attempt is counted (below). Everything else is
  callable, renders and saves included.
- `bulk.mesh_upload({object, positions: Float32Array, face_vertices: Int32Array,
  face_sizes: Int32Array, smooth?})`: typed arrays into `ba_mesh_upload` without JSON.
- `params` (the caller's object) and `console` (lines returned in `logs`).
- `fs` (its methods: script.run's summary): UTF-8 text files under the `root` param (read and write) and
  the module paths (read only), by relative path, refused outside them like imports; writes are
  atomic (temporary file + rename) and listed in `files`.
- `ba.step(name, fn, inputs?)`: runs `fn(inputs)` and checkpoints the scene in RAM (a .blend in
  the session's shm dir), keyed by the previous step's key, the name, `String(fn)`, the inputs'
  JSON and the imported module files. A re-run skips steps whose key has a checkpoint (their
  recorded value comes back; the scene is restored lazily, before the next call that needs it)
  and resumes at the first changed or failed step. At most 64 checkpoints or 4 GiB per session,
  least recently used first out. Restoring a checkpoint replaces Blender's data (file open), so
  D/C handles taken before skipped steps fail after them ("has been removed", with a hint): take
  handles inside steps or after them. Re-resolving handles by name would need the RNA shim.
- Atomic: the scene is saved in RAM before the run's first change; a failing run is rolled back
  to it unless `atomic: false`.
- Nothing else: no network, process, timers, `eval`/`Function`, other files.

Since stage 4 the result is compact: `{summary: {calls, errors, logs, elapsed_ms, steps_run?,
steps_skipped?}, result, result_truncated?, truncated, changed?, problems?, warnings?, files?,
first_error?}`; the return value is cut past `max_result_bytes` (32 KiB) unless
`full_result: true`, and `detail: true` adds logs, per-command calls, steps and modules.
`changed` and `problems` come from the scene digest diff and scene.validate's facts for runs
that changed the scene. Errors are one line `file:line:col (step 'x'): message` plus one hint
line (the fix, "re-run resumes at step 'x'", "rolled back"). Before stage 4:

The result is `{result, logs, truncated, calls: {count, elapsed_ms, commands: {name:
{count, errors, elapsed_ms}}}, first_error?, elapsed_ms}`. `first_error` is the first failing call
(caught or not) with its line and column. An uncaught error fails the request with the
failing command's code and hint when a `ba` call threw it, `TIMEOUT` for the time
limit, `VALIDATION_ERROR` for syntax the VM refuses, and the new `SCRIPT_ERROR` for
anything else (TypeError, the program's own `throw`, heap limit); `details` carry
`kind`, `line`, `column`, `logs`, `calls` and `first_error`.

Front doors, all from the registry with nothing hand-written: `ba script.run --code ...`,
`ba script FILE|-` (sugar that reads the program from a file or stdin), MCP tool
`script_run`, `ba batch` lines, and `background: true` (a job; `job.wait` returns the
result). `ba describe script.run` is the documentation: globals, error fields, what is
supported, limits.

## Modules and source size

script.run uses psychoscript-std's module system (static and dynamic `import`, live bindings,
one instance of each module per run, errors and stack frames naming the file) with ba's loader
(`script_modules.rs`). The builtins `bpy` (the RNA binding's JavaScript) and `mathutils` are
compiled once per process and evaluated per run by their first importer; the program's first
line imports them and makes D, C, bpy, mathutils and its types the program's globals, so
`ob === C.active_object` holds across modules. Other bare names (`url`, `util`, ...) are left to
psychoscript. Module paths come from `module_paths` or `config.script_module_paths`; files are
only read, and absolute specifiers, `..` escapes and symlinks leaving the paths are refused.
Compiled modules are cached in the daemon (one module system per module paths) by path, size
and modification time.
`config.script_max_source_bytes` (64 MiB) is a sanity cap on the program and each module.

## python.* counter

Every top-level `python.exec` / `python.run_file` and every refused python attempt from a
script is counted per session and logged, to rank the commands scripts still lack:

- `session.info` gains `python: {total, script_attempts, top: [{fingerprint, command,
  count}] (5 most frequent), log}`.
- One JSON line per call is appended to `python-calls.jsonl` in the persistent state dir
  (`BLENDER_AGENT_STATE_DIR`, else `$XDG_STATE_HOME/blender-agent`, else
  `~/.local/state/blender-agent`; `%LOCALAPPDATA%\blender-agent` on Windows), so it survives
  reboots: `{"ts": <unix s>, "session": "<id>", "command": "python.exec", "fingerprint":
  "<line> #<8 hex>", "via_script": false}`. It rotates to `python-calls.jsonl.1` at 1 MiB, so at
  most 2 MiB are kept. Nothing leaves the machine. Processes cargo runs (tests, `cargo run`)
  get `BLENDER_AGENT_STATE_DIR=target/test-state` from `.cargo/config.toml`, so tests never write
  to the real log.
- The fingerprint is the first code line that is not blank, a comment or an import, cut
  to 60 characters, plus an FNV-1a hash of the whole code; for `python.run_file` it is
  `file <name>: <fingerprint of the file>`; for operators `ops.call <op>`.

## Cancel

A background script (`background: true`) stops promptly on `job.cancel`: the program runs
under `Program::run_async` driven by a small `block_on` on its thread that checks a
cancel flag every 5 ms (compute past 1 ms runs on the VM's worker, so the thread is free
to check); the actor thread sets the flag when the job scope is cancelled, and a `ba`
call made after that interrupts the run. Tested for a pure `while (true) {}` and a loop of
calls: both end `cancelled` well within 2 s and the session keeps serving.

## Fit check (phase 1)

| | |
|---|---|
| Toolchain | psychoscript: edition 2024, `rust-version = 1.99.1` (enforced by cargo). blender-agent: edition 2024, no toolchain file or MSRV; linux's default stable is 1.99.1. No change needed there; any other builder needs rustc >= 1.99.1. Adding `rust-version = "1.99.1"` to the workspace would make that explicit. |
| Dependency | git dependency on psychoscript dev aae9ce9 (#258 merged), `default-features = false`: no ICU4X locale tables (~5 MB) and no serde_json `preserve_order` (the PR's default-on `preserve-order` feature). Switch to the released crate once #258 is in a release. |
| Dependency tree | 99 crates (normal + build) without `locale`, 121 with. oxc 0.159 parser stack, regress, num-bigint, url/idna, tz-rs, icu_locale_core, unicode-normalization, serde_json (`preserve_order`, `float_roundtrip`), libc. No C, no cc/cmake/bindgen, no `-sys` crates; build scripts are pure Rust. `#![deny(unsafe_code)]` except one module of OS clock calls. |
| Licenses | MIT, Apache-2.0, Unicode-3.0, Zlib, Unlicense; `self_cell` is Apache-2.0 OR GPL-2.0-only (Apache applies). All GPL-3.0-compatible. |
| Binary | ba-daemon +11.7 MB (9.18 to 20.89 MB; libm was already linked through Blender). Linked into `ba` it would cost +11.3 MB, 2.9k to 16.9k relocations, a libm.so.6 NEEDED and about +110 us on `ba --version` (369-382 to 481-526 us medians under load) even with lazy construction, which is why it lives in the daemon only. |
| VM cost | Create + run `return 1+1`: 3.1 us in-process; `script.run {code: "return 1"}` in the daemon (thread, compile, run): 0.15 ms. |
| Language | async/await, destructuring, map/filter/reduce, try/catch/finally, Error subclasses with fields, JSON, template and tagged strings, classes (public fields, static, getters, super), closures, generators, optional chaining, `??=`, Map/Set, RegExp with named groups, BigInt, typed arrays, iterator helpers: all ran. Not supported: `#private` fields and static blocks (syntax error with a hint), arbitrary `Symbol()`, `new` on plain functions, program callbacks passed to host functions, `eval`/`Function`, timers, `globalThis`. Value depth across the boundary defaults to 32; script.run raises it to 128. Source limit 256 KiB. |
| Maturity | Repo since 2026-07-03; 201 merged PRs, all in the last 30 days; 0 open issues (7 closed), 10 open PRs; maintained by the anomalyco team. Rust crate 0.2.1 (2026-12-04), dev ahead of it; 0.x API that grows weekly (sessions, modules). 372 tests plus 884 conformance cases recorded from the TypeScript reference and test262 parity; `cargo test -p psychoscript --no-default-features`: 371 passed, 0 failed on linux. |

## Design

`crates/ba-commands/src/handlers/script.rs`. Blender may be touched only from the actor
thread, so the actor runs the program for its whole duration with psychoscript's offload
off: every host function runs there, a `ba.*` call dispatches in-process (its host function
reaches the session through a thread-local set for the run), and the RNA binding (`D`, `C`,
`ba_shim_rna.cc`; design and numbers in the runtime half of the architecture note) reads and
writes Blender data in place with `HostFunction::direct`. `job.cancel` of a background script
is checked at every call, and a watcher thread suspends a program that computes without
calls. Nothing else runs on the actor thread meanwhile (the script is one scene-plane request).
A panic in the VM is caught and returned as `INTERNAL_ERROR`.

The spec lives in `crates/ba-spec/src/specs/script.rs` and is always present. Without the
feature the handler returns `INVALID_STATE` with the rebuild command as fix hint, so the
registry, CLI, MCP and docs stay identical across builds.

`ba` (the CLI) does not link psychoscript: `ba script` and MCP `script_run` send one
request over the socket. Checked: no psychoscript or oxc symbols in `ba`; `ldd` is
libc + libgcc_s; size and `--version` below.

## Security model

- The VM is the boundary for the program itself: no ambient authority (fs, net,
  process, timers, `eval`), only the globals above. Limits: `timeout_ms` (wall clock,
  default `config.default_timeout_ms`), `max_heap_mb` (default 1024), `max_output_bytes`
  (default 4 MiB), value depth 128, source 256 KiB. Verified by tests: `while(true){}`
  ends with `TIMEOUT`, an unbounded array with `MemoryLimitExceeded`, `require('fs')` is
  ba's fs (`readFileSync` throws), `fetch`/`setTimeout`/`process` are undefined.
- It is not a boundary for what commands can do: the program has every command's
  power, including `python.exec`, `ops.call`, `session.save`, `asset.export` and
  `addon.install`. script.run is an orchestration layer, not a sandbox for untrusted
  scene edits. If that is wanted, the allow list in `commands` is the place (for example
  a config key that drops `python.*`, `addon.*` and file-writing commands).
- Gaps: a running command is not interrupted by the timeout or by `job.cancel` (the
  program stops at its next step or call); one pathological regex match cannot be
  interrupted (psychoscript known issue); a script holds the session's actor for its
  whole run, like any scene-plane request.

## Numbers

linux, release builds, load average about 28 from other lanes, so absolute values are
noisy; ratios held across reruns.

**CLI unchanged.** `ba` built with `cargo build --release -p ba-cli` on this branch vs
origin/main (ffc6da3), hyperfine `-N --warmup 20 -r 500`, three rounds, load about 10-17:

| | origin/main | spike |
|---|---|---|
| size | 5,666,648 B | 5,709,552 B (+43 KB: the script.run spec text and `ba script`) |
| ldd | libc, libgcc_s | libc, libgcc_s |
| psychoscript / oxc symbols | 0 / 0 | 0 / 0 |
| `ba --version` median | 260-265 us | 249-264 us |
| `ba scene.inspect` (warm session) median | 616-656 us | 617-692 us |

ba-daemon with the feature: 21.2 MB (9.2 MB without).

**Per-call overhead** (hyperfine `-N`, medians; `scene.object_inspect` itself costs about
68 us):

| | wall | per call |
|---|---|---|
| 200 calls in one `ba script` | 19.4 ms | 97 us |
| 200 lines in one `ba batch` | 16.3 ms | 81 us |
| 200 calls from code mode through `ba mcp` (node runner, minus its 27.9 ms start) | 46.0 ms | 230 us |
| 200 separate `ba scene.object_inspect` processes | 200 x 0.70 ms | 700 us |
| one `ba script` with `return 1` | 0.59 ms | |

Inside the daemon the VM adds 11-13 us per call for small results and about 25 us for
`object_inspect`-sized ones (thread hand-off plus JSON to VM values); a VM-only loop runs
1000 `JSON.stringify` calls in 0.6 ms.

**Shot review workflow** (`docs/examples/code-mode-shots.js`, ported to
`notes/psychoscript-shots.js`; same framing results, 2 renders included):

| front door | harness round trips | MCP/socket requests | wall (no model time) | program written | read back |
|---|---|---|---|---|---|
| plain MCP tools | 21 | 21 | n/a | 21 tool calls | every result |
| CLI, one command per call | 21 | 21 | ~21 x 0.7 ms + work | 21 shell calls | every result |
| shell + `ba batch` | 4 (can't branch inside a batch) | 4 | 533 ms | 2,214 B JSONL | 10,682 B |
| code mode + `tools.ba.*` | 1 | 22 | 634 ms | 3,859 B | 1,005 B |
| code mode or shell + `ba script` / MCP `script_run` | 1 | 1 | 499 ms | 3,366 B | 1,702 B (1,045 B without `calls`) |

Renders are 484 ms of the 499. At about 4 bytes per token the program is about 840 tokens
vs 960 for code mode (`ba.camera.fit` vs `tools.ba.camera_fit`, error fields instead of
parsing the message), and the batch path reads about 2,700 tokens of intermediate results
back into the model where the script returns about 260 (+165 for `calls`).

So: against code mode + `tools.ba.*`, script.run saves per-call MCP overhead (about
230 us to about 100 us per call) and gives structured errors, but not round trips; both
are one harness turn. Against everything else (plain MCP, CLI agents, shell + batch) it
turns N turns into one, which is where the time and tokens are.

**Bulk typed arrays:** a 300 x 300 grid (90,000 vertices, 89,401 quads) built in JS:
`bulk.mesh_upload` 2.5 ms vs `mesh.from_data` with JSON arrays 150 ms (27 ms vs 235 ms
for the whole script; the rest is the VM computing the grid). 100 x 100: 0.44 ms vs 16 ms.

**Python replacement probe** (typical `python.exec` uses from ~/work/ba-r2-eval runs):

| use (run) | python.exec | script.run | verdict |
|---|---|---|---|
| active camera at frames (r1-ds-cli, r4-ds-cm) | 145 B, 3.9 ms | 166 B, 2.4 ms (`marker.shots` + map) | same result; replaced |
| ball screen bounds per camera over frames via `world_to_camera_view` on evaluated vertices (r3-ds-cm) | 593 B, 43 ms | 225 B, 4.4 ms (`camera.project` exact over a range) | same numbers; replaced, 10x faster |
| render settings readout (r3-ds-cm) | 431 B, 3.9 ms | 330 B, 2.9 ms (`render.configure {}` + `rna.get`) | replaced; cycles device needs one more `rna.get` |
| driver variable target typo repair (r1-ds-cli) | 292 B, 4.0 ms | 640 B, 3.2 ms (`scene.object_inspect` drivers + `rna.set`) | replaced, longer |

Of 58 eval calls that mention Python, 18 touch `os`/files/`tempfile`/`subprocess`, which
script.run deliberately cannot do; the rest are scene reads and edits that commands
(often `camera.project`, `rna.get/set`, `scene.object_inspect`) cover once a loop around
them is cheap.

## serde_json key order (resolved by anomalyco/psychoscript#258)

psychoscript 0.2.1 turned on serde_json's `preserve_order`; cargo unifies features per
build, so every crate's `serde_json::Map` became an `IndexMap` in builds with the
feature. That changed output order in one-build workspaces (`ba describe --json`),
failed 3 key-order tests (ba-docs array alternatives, generated command reference,
MCP error JSON) and grew `Value` from 24 to 72 bytes, so clippy reported 587
`result_large_err`.

#258 moves `preserve_order` behind a default-on `preserve-order` feature; with
`default-features = false` psychoscript keeps program key order in its own `Data`
type. With that commit: no `preserve_order` in the tree (only `float_roundtrip`, which
changes number parsing precision, not types); workspace tests with the feature pass
(439 passed, 0 failed); clippy `-D warnings` with the feature is clean; and `ba
describe scene.inspect --json`, `ba describe script.run --json`, `ba commands --json` and
`ba describe --errors --json` are byte-identical between a default `ba` and one from a
single `cargo build --workspace --features ba-daemon/script,ba-commands/script`.

## Staged path to optional Python

1. **Orchestration (this spike):** loops, branching, retries and checks around commands
   in one request. Replaces the python.exec calls that only read or set scene state, and
   the shell + batch and multi-turn CLI patterns.
2. **Bulk data:** typed-array reads and writes for positions, attributes, UVs, weights,
   pixels, so generated geometry and per-vertex analysis do not need bpy. Writes exist
   for meshes (`bulk.mesh_upload`); reads need small shim ops (a span copy like
   `vert_positions()`) under the shim lock, then one host function each.
3. **Generic command gaps:** what the probe still needed Python for, as commands
   (file-system helpers are out of scope by design; temp/output dirs could come from the
   daemon, e.g. a session work dir in `session.info`).
4. **Python optional:** with 1-3, `python.exec` becomes an add-on escape hatch rather
   than the default fallback. Kits stay Python unless ported to scripts.

## Risks

- psychoscript is young (months old, 0.x, weekly API additions). Pin an exact version
  and budget for API updates; the surface used here is small (`Runtime`, `Limits`,
  `HostFunction`, `Namespace`, `HostValue`, `TypedArray`, `Outcome`).
- The git pin until #258 is released.
- +11.7 MB ba-daemon, +99 crates to build (about 15 s of extra release build on linux).
- Agents' JavaScript habits: `#private` fields are refused with a hint.
- A long script holds the session: other requests to the session wait, as for any
  long command.

## Recommendation

Go, in stages: land behind the feature with the #258 pin, then switch to the released
crate and turn it on by default in ba-daemon. It costs nothing on the CLI, about
100 us per command in the daemon, and is the one front door that gives plain-MCP and CLI
agents code mode's single round trip with structured errors. Next: wire `job.cancel` to
stop a background script, add the read side of bulk data (shim ops for positions and
attributes), and decide whether script.run should be able to call `python.*`.

## Stage 1 numbers (main, feature on)

Per-call overhead in the daemon (promise-returning calls, `run_async`): 4-9 us for small
results (`marker.shots`), 21-34 us for `scene.object_inspect`; a trivial script 0.20 ms.
200 `scene.object_inspect` calls: one `ba script` 13.5 ms, one `ba batch` 22.9 ms (hyperfine
medians, load about 10). `ba` (built with `-p ba-cli`): 5,685,512 B vs 5,637,528 B on
origin/main, ldd libc + libgcc_s, no psychoscript symbols, `ba --version` 250-259 us vs
251-255 us.

## Test results (spike)

- `cargo fmt --all --check`: clean.
- `cargo clippy --workspace --all-targets -- -D warnings`: clean. With
  `--features ba-daemon/script,ba-commands/script`: 587 `result_large_err` (key order section),
  nothing else (`-A clippy::result_large_err` is clean).
- `cargo test --no-fail-fast --workspace -- --test-threads=1` (default): 443 passed, 0 failed,
  19 ignored.
- Same with `--features ba-daemon/script,ba-commands/script`: 441 passed, 3 failed, 19 ignored.
  The 3 failures are all key order (serde_json `preserve_order`), none is script.run's:
  - `ba-docs` lib `array_item_alternatives_list_their_shared_fields`: the shared fields of
    array item alternatives come out in schema order (`rows[].name, rows[].full,
    rows[].count`) instead of sorted.
  - `ba-docs` `rs18_docs::committed_reference_is_current_when_rust_generated`:
    docs/COMMANDS.md generated in that build lists properties in schema order, so it
    differs from the committed (sorted) file from line 138.
  - `ba-mcp` `rs17_mcp::mcp_validation_errors_match_daemon_errors`: the MCP error JSON keys
    are in insertion order (`ok, code, message, retryable, fix_hint, details, describe`)
    where the test expects sorted.
- script.run's own tests: `crates/ba-commands/tests/script_run.rs` (feature: calls, logs,
  counts, caught and uncaught errors with locations, validation, unknown and forbidden
  commands, sandbox, time/heap/output limits, `Promise.all`, `bulk.mesh_upload`),
  `crates/ba-commands/tests/script_run_stub.rs` (default: `INVALID_STATE` with the rebuild
  hint), `crates/ba-daemon/tests/script_socket.rs` (feature: over the socket, uncaught code,
  background job + `job.wait`), `ba-cli` unit test for `ba script FILE`; the spec contract,
  example-dispatch, result-schema, canonical-name and documented-defaults tests cover
  the spec.
- `tear/check.sh`: 62 property tests passed; model-based 6/6 passed.
