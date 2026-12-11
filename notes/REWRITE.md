# Baku v2 — Pure-Rust In-Process Blender Rewrite

> **Historical record.** This is the REWRITE plan and its measurements. It mentions the scenes, hardware and paths used at the time (for example a clay-style production scene and an RTX 5090 on Linux); those are examples, not requirements. The current interface is scene-, style- and platform-neutral: see [AGENT_GUIDE](docs/AGENT_GUIDE.md), [COMMANDS](docs/COMMANDS.md) and [PLATFORMS](docs/PLATFORMS.md).

**License:** GPL-3.0-or-later (Rust links Blender 5.3.0 directly in-process via `libbaku.so`).  
**Reference oracle:** The Milestone 1 Python implementation is preserved at git tag `python-m1`. Once all 18 Rust work packages integrate and pass `cargo test`, the old Python code is removed from `main`.

---

## 1. Architecture Overview

Our entire implementation is **100% pure Rust**, split cleanly into two native binaries so the hot CLI path has **zero** dynamic-loader overhead:

```text
  +------------------------------------------------------------------------+
  |  AI Agent / Human / Script                                             |
  +-------------------+---------------------------------+------------------+
                      | MCP stdio (JSON-RPC 2.0)        | CLI (`ba`, 760 KB)
                      v                                 v
  +------------------------------------------------------------------------+
  |  `ba`  (Pure Rust client/MCP/supervisor/docs binary — links ONLY libc) |
  |  * 0.31 ms end-to-end CLI -> daemon -> CLI round-trip!                 |
  |  * `ba batch` JSONL pipelining over 1 Unix-socket connection           |
  |  * `ba commands` / `ba describe` / `ba search` from `ba-spec`          |
  |  * `ba mcp` stdio server (generated schemas + inline PNG thumbnails)   |
  |  * `ba daemon` / `ba pool` / `ba job` / `ba config` / `ba docs`        |
  +------------------------------------+-----------------------------------+
                                       | Unix domain socket (0600)
                                       | 4-byte u32 BE length-prefixed JSON
                                       v
  +------------------------------------------------------------------------+
  |  `ba-daemon`  (Pure Rust session daemon — links `libbaku.so`) |
  |  * In-process Blender 5.3.0 (Vulkan EEVEE + Cycles CUDA/OptiX + Py3.13)|
  |  * Main-thread command actor + multi-client socket server              |
  |  * Priority job queue with live per-frame progress & cancellation      |
  |  * Snapshot stack + rich Rust `snapshot.diff` (objects, transforms,    |
  |    custom props, drivers, 5.x layered fcurves/keyframes, materials)    |
  |  * Pure-Rust `ba-imaging` luminance stats, thumbnails & contact sheets |
  |  * Configurable warm worker pool + shared Vulkan/Cycles shader cache   |
  |  * Idle-timeout VRAM release + startup shader prewarm                  |
  +------------------------------------+-----------------------------------+
                                       | Direct in-process C ABI (`ba_*`)
                                       v
  +------------------------------------------------------------------------+
  |  `libbaku.so` (Blender 5.3.0 + thin `ba_shim.cc`, GPL-3.0)    |
  |  * Built from pinned Blender v5.3.0 (02f0899d78e3), WITH_HEADLESS=ON,  |
  |    WITH_VULKAN_BACKEND=ON, WITH_CYCLES=ON (CUDA+OptiX), WITH_PYTHON=ON |
  |  * Embedded Python is ONLY an agent-facing capability (`python.exec`,   |
  |    `python.run_file`, `addon.*`), never our implementation layer        |
  +------------------------------------------------------------------------+
```

### Why Two Binaries (`ba` vs `ba-daemon`)?
We measured a huge systems win during skeleton prototyping:
- When `ba` linked `libbaku.so` directly, Linux `ld.so` spent **45.05 ms** loading & relocating Blender's 227 MB library + 60 bundled shared libs before `main()` even ran.
- Splitting `ba` (760 KB, links only `libc.so.6`) from `ba-daemon` (848 KB, links `libbaku.so`) dropped end-to-end `ba --socket ... session.ping` to **0.31 ms** — a **106× speedup** over `uv run ba` (32.95 ms) and **87× faster** than `.venv/bin/ba` (26.93 ms)!

---

## 2. Cargo Workspace Layout (12 Crates)

| Crate | Purpose | Links `libbaku.so`? |
|---|---|---:|
| `crates/blender-sys` | Raw + safe RAII FFI bindings to all 33 `ba_*` C ABI functions (`BlenderEngine`). | **Yes** |
| `crates/ba-protocol` | 4-byte length-prefixed JSON framing, `Request`/`Response`/`ProgressEvent`, `ErrorCode` + `fix_hint`, `BaConfig`, `/dev/shm` binary mesh buffers. | No |
| `crates/ba-spec` | Single source of truth `SpecRegistry` (~72 agent-first `CommandSpec`s) + JSON Schema validator. | No |
| `crates/ba-imaging` | Pure-Rust `image` crate luminance stats, fast thumbnails, and contact-sheet PNG compositor with crisp 5×7 pixel-font labels. | No |
| `crates/ba-supervisor` | Named session registry (`0600` JSON + `flock`), auto-start, crash recovery, idle shutdown, shared shader cache, startup prewarm, warm worker pool. | No |
| `crates/ba-commands` | All ~72 command handlers composed over `blender-sys`, `ba-imaging`, `ba-supervisor`, plus pure-Rust `diff.rs` & `scene.validate` rules engine. | **Yes** |
| `crates/ba-daemon` | `ba-daemon` binary: multi-client Unix-socket server, main-thread Blender actor, priority job queue with progress & cancellation, idle timer. | **Yes** |
| `crates/ba-mcp` | Zero-bloat Rust stdio MCP JSON-RPC 2.0 server with generated tool schemas & inline PNG/thumbnail `ImageContent`. | No |
| `crates/ba-docs` | Deterministic `docs/COMMANDS.md` generator + `--check` verifier. | No |
| `crates/ba-cli` | `ba` binary (760 KB, 0.31 ms startup): typed flags, `ba batch`, `ba commands/describe/search`, `ba daemon/pool/job/config/mcp/docs`. | No |
| `crates/ba-bench` | Reproducible benchmark binary measuring toy + real `clay.blend` scenes. | **Yes** |
| `crates/ba-proof` | End-to-end in-process proof binary exercising `clay.blend` (EEVEE Vulkan, Cycles OptiX/CUDA, 16-frame `RE_RenderAnim`, `CTRL_worker`, embedded Python). | **Yes** |

---

## 3. Measured Baseline (Python M1) vs In-Process Rust Proof vs Targets

All measurements taken on `linux` (32-core Ryzen 9 9950X3D, NVIDIA GeForce RTX 5090 32 GB, Blender 5.3.0 Vulkan + OptiX/CUDA) on the real 11 MB production scene `clay.blend` (122 objects, 58 materials, 210 modifiers [58 SUBSURF + 146 DISPLACE], 78 drivers, world haze):

| Metric | Python M1 Baseline | Rust In-Process Proof (Measured Now!) | Milestone 2 Target |
|---|---:|---:|---:|
| CLI `session.ping` wall time | 32.95 ms (`uv run ba`) / 26.93 ms (`.venv`) | **0.31 ms** (`ba`, **106× faster!**) | <= 1.5 ms |
| Daemon init (no GPU / with Vulkan GPU) | 246.95 ms (subprocess) | **138.39 ms** / **589.16 ms** | <= 250 ms / 700 ms |
| Open 11 MB `clay.blend` (122 objs) | 17.89 ms | **19.43 ms** | <= 25 ms |
| Set `CTRL_worker["jaw_open"]` | ~0.5 ms (IPC) / 33 ms (CLI) | **0.43 µs** (in-process) / **~0.35 ms** (CLI) | <= 1 µs / <= 1.5 ms |
| Depsgraph eval (122 objs, 78 drivers) | 0.53 ms | **0.39 ms** | <= 1 ms |
| `scene.inspect` (122 objs) | 1.90 ms (41.9 KB) | **0.25 ms** (22.1 KB, **7.6× faster!**) | <= 0.5 ms |
| `snapshot.diff` after adding keyframes | **BROKEN** (0 modified, 122 unchanged!) | Captures all 78 drivers + layered fcurves + materials | 100% accurate, <= 2 ms |
| Single 320×180 EEVEE preview (full subdiv) | 1,013 ms | 1,024 ms | 1,000 ms (exact full subdiv) |
| Single 320×180 **fast EEVEE preview** (`simplify=0`) | N/A | **282.8 ms** (**3.6× faster!**) | <= 300 ms |
| Single 320×180 **Workbench layout preview** (`simplify=0`) | N/A | **19.8 ms** (**51× faster!**) | <= 35 ms |
| 16-frame 320×180 EEVEE sequence (`workers=1`) | 1,070 ms/frame (~17.1 s) | **369.5 ms/frame** (5.91 s via ONE `RE_RenderAnim`, **2.9× faster!**) | <= 400 ms/frame |
| 16-frame 1080p 12spp EEVEE sequence (`workers=1`) | ~21 s (separate calls) | **558.8 ms/frame** (8.94 s via ONE `RE_RenderAnim`) | <= 600 ms/frame (1 worker), <= 250 ms/frame (4-worker warm pool) |
| 6-frame 320×180 contact sheet | 6,297 ms (1,044 ms/frame) | ~2.2 s (ONE `RE_RenderAnim` + Rust `image` tile!) | <= 2.5 s (EEVEE full), <= 1.6 s (`eevee_fast`), <= 0.2 s (`workbench`) |
| Cold shader compile vs shared disk Vulkan cache | 63.48 s (empty cache) / 2.43 s (cached) | 44.5 s (1st ever) → **1.55 s** (disk cache hit, **28.8× faster!**) | <= 2.0 s warm-cache boot, 0 s on warm worker pool |
| Cycles GPU (RTX 5090 headless) | Untested | **OPTIX & CUDA BOTH PROVEN!** (non-blank volumetric clay render) | Full Cycles OptiX/CUDA support |
| Binary / library footprint | 1.3 GB portable Blender + Python venv | `ba` **760 KB**, `ba-daemon` **848 KB**, `libbaku.so` **227 MB** (1.2 GB portable bundle) | < 2 MB Rust binaries |

### Key Performance Findings Baked into the Design
1. **Why separate `render.render()` calls took 1.0–1.25 s on `clay.blend`:** Every single call creates and destroys a fresh render `Depsgraph` across 58 `SUBSURF` + 146 `DISPLACE` modifiers (~800 ms CPU).
   - **Fix 1 (Ranges & Contact Sheets):** Render contiguous/stepped ranges via **ONE `RE_RenderAnim`** call (builds render depsgraph once -> drops 320p from 1,070 ms/f to **369 ms/f** and Workbench to **7 ms/f**!).
   - **Fix 2 (Single Previews):** Expose explicit `preview_mode`: `workbench` (**20 ms**), `eevee_fast` (`use_simplify=true, simplify_subdiv=0`, **283 ms** — critically **never** toggles `use_shadows`/`use_raytracing`, which triggers a 3.3 s EEVEE shader recompile!), and `eevee_full` (100% production fidelity).
2. **Cold 40–63 s shader compiles on parallel workers:**
   - **Fix 1:** Always share one persistent `XDG_CACHE_HOME` across all workers so Blender's `vk-spirv-cache`, `vk-pipeline-cache`, and Cycles OptiX cache are shared (cuts 63 s → **1.55 s**).
   - **Fix 2:** Maintain a configurable **warm `ba-daemon` worker pool** (`pool.scale`, `pool.prewarm`) that stays alive and pre-loaded for parallel chunked `render.sequence` / shot rendering (**0 s** shader compile!).
3. **Pure-Rust imaging (`ba-imaging`):** Computes luminance stats and composites contact sheets with 5×7 pixel-font labels directly in Rust (`image` crate) without loading PNGs back into `bpy.data.images`.

---

## 4. Blender Build Recipe & Upgrade Maintenance Plan

- **Build script:** `tools/build-blender.sh` (pinned to Blender `v5.3.0`, commit `02f0899d78e374b63e7181d9061e1f7ab03419cc`, OptiX headers `v8.1.0`). Measured clean build time on 28 cores + `ld.lld`: **6 min 27 s**.
- **Minimal upstream patch:** `patches/blender-5.3-ba-lib.patch` touches only 4 upstream files (`CMakeLists.txt`, `source/creator/CMakeLists.txt`, `source/creator/creator.cc`, `source/creator/symbols_unix.map`) plus adds 2 self-contained files (`source/creator/ba_shim.h`, `source/creator/ba_shim.cc`).
- **Upgrading to Blender 5.4 / 6.0:** Rebase the tiny ~60-line patch onto the new release tag, adjust any renamed internal Blender headers in `ba_shim.cc` (zero Rust crate API changes needed as long as `ba_shim.h` stays ABI-stable!), rebuild with `tools/build-blender.sh`, and run `cargo test --workspace`.

### Embedded Python Policy
Blender is built with `WITH_PYTHON=ON` ONLY so users/agents retain full access to:
- Installed add-ons & extensions (`addon.list`, `addon.enable`, `addon.disable`, `addon.install`) and Python-implemented operators (including Cycles preferences & glTF/FBX addons)
- Agent-supplied Python scripts (`python.exec`, `python.run_file`) with configurable timeouts (no 60 s cap!)
- Python-expression drivers when explicitly opted in (`allow_python_expr: true`; simple-expression drivers evaluate natively in C++ with zero Python overhead).

Our own implementation layer (CLI, daemon, supervisor, worker pool, spec registry, validation, diffing, imaging, MCP, docs, tests, benchmarks) is **100% pure Rust**.
