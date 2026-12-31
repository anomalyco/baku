# Baku Contributor & Agent Rules

## NO ARBITRARY TIMEOUTS, CAPS, OR LIMITS — EVER
- **DO NOT ADD ANY ARBITRARY TIMEOUTS, CAPS, OR LIMITS ANYWHERE IN BAKU — NO HARDCODED WALL-CLOCK DEADLINES, NO ARTIFICIAL FRAME/PARTICLE/RESOLUTION/SIZE/MEMORY/COUNT CEILINGS, NO SILENT CLAMPS OR TRUNCATIONS!**
- **LONG-RUNNING LIVE OPERATIONS (REMOTE BAKES, FLUID/CLOTH/SNOW/HAIR SIMS, MULTI-GIGABYTE TRANSFERS, HEAVY CYCLES RENDERS, CLOUD PROVISIONING) MUST NEVER BE KILLED BY AN ARBITRARY WALL-CLOCK TIMEOUT WHILE ACTIVELY MAKING PROGRESS OR HEARTBEATING!**
- **USE REAL LIVENESS HEARTBEATS, EXPLICIT CANCELLATION, USER-CONFIGURED BUDGETS, AND REAL SAFETY INVARIANTS ONLY (INTEGER OVERFLOW, SLICE/FILE BOUNDS, POINTER CYCLE DETECTION, PATH CONFINEMENT, REAL HARDWARE/DRIVER LIMITS) — NEVER INVENTED LIMITS!**

## Zero JSON — Forbidden Everywhere
- **JSON is forbidden in Baku — everywhere.** Do not introduce JSON on the wire, in IPC/RPC protocols, in frame/plate/render/sim caches, in receipts or manifests, in scene/motion/physics/mesh/hair/cloth/snow/fluid data, or in new configs or internal APIs.
- Use **packed, versioned, little-endian binary formats** for all wire protocols, caches, manifests, receipts, and data (`baku.bin-rpc/1` `BKU1`/`BKU2`, `BSG1`, `BAHAIR03`, `BSC1`, `BEV2`, `.bmot`, `.bfluid`, `.bsnow`, `BPRF`, etc.).
- Use **TOML** (`extension.toml`) only where human-edited configuration is required.
- Never expand legacy JSON surfaces; only retain JSON where an external third-party standard strictly requires it (for example glTF or MCP wire envelopes).

## Pure Blood, Zero Python / JS
- Blood (`ba run *.blood` / `program.run`, `bindings/blood/`, `bindings/blood/baku_client/`, `libba_ffi`) is the sole scripting and native client language.
- Do not add JavaScript, Psychoscript, or Python scripts/bridges/tooling.

## Code Is the Spec
- Do not create or commit spec files, internal research notes, audit ledgers, or benchmark writeups into the repository. The code and tests are the spec.

## Product Direction, Blender Compatibility & Bloodshot Interop
- **Standalone Blender-compatible engine & editor:** Baku remains a standalone, agent-driven, Blender-compatible 3D engine and editor. Keep full `.blend` compatibility, Blender/Cycles 5.3+ rendering and simulation parity, and Blender/Baku API/interface compatibility up to date as Blender evolves.
- **Maximum seamless Bloodshot interop:** Provide first-class, low-overhead interop for using Baku inside Bloodshot (pure-binary `BKU1` RPC including `ProgramRun`, shared `pkg/baku_client`, warm persistent workers, and zero-copy cross-process `wgpu` GPU leases) without compromising Baku's standalone Blender-compatible architecture.

## Parity & Correctness
- **Blender >= 5.0 parity only:** target strict Blender / Cycles 5.3 parity. Do not add legacy pre-5.0 shims.
- **NO ARBITRARY TIMEOUTS, CAPS, LIMITS, OR WORKAROUNDS:** NEVER invent artificial wall-clock timeouts or size, dimension, resolution, count, or budget ceilings that do not exist in stock Blender/Cycles. Keep only real safety checks (integer overflow, slice/file bounds, pointer cycle detection, path confinement) and real liveness heartbeats.
- **Generic engine core:** keep domain/character logic out of Baku core; expose generic extension hooks (`ba-ext` v2 / `BEV2`) instead.
- **C ABI stability:** never reorder, remove, or repurpose existing `BaHostApi` slots; append new slots only.
- **Never weaken existing test assertions** to make a test pass; fix the root cause.

## Skill & Guide Hygiene (Eval-Gated)
- **Keep `SKILL.md` and `ba guide` terse and zero-bloat.** Treat every edit to `.opencode/skills/baku/SKILL.md`, `blood/ba-spec/guide.md`, or guide references with extreme care—never pile on prose, repetition, or negative "don't do X" rules.
- **Every skill or guide change must be backed by evals:** cover any addition or modification with a new or extended real end-to-end eval scenario in `crates/ba-bench`, and verify existing evals do not regress.