# Moving to Blender 5.4 and Following Upstream Releases

Status: **plan** (no code changes). Repo: `anomalyco/blender-agent`.
Current pin: Blender `v5.3.0` (`02f0899d78e3`, `patches/blender-5.3-ba-lib.patch`).
Checked: 2026-12-08 against [Blender 5.4 milestone](https://projects.blender.org/blender/blender/milestone/52) and [5.4 release notes](https://developer.blender.org/docs/release_notes/5.4/).

## 1. Blender 5.4 Schedule & Current State

| Phase | Start date | Branch | Status |
|---|---|---|---|
| Alpha (features/changes) | 2026-09-30 | `main` | **Active now** |
| Beta (bug fixes only) | 2027-02-03 | `blender-v5.4-release` | ~8 weeks out |
| Release Candidate | 2027-05-04 | `blender-v5.4-release` | — |
| Release | 2027-05-11 | `blender-v5.4-release` | — |

Release cadence: 3 releases/year (Alpha → Beta → RC → Release).

## 2. Verified 5.4 Changes Touching `ba`

Because 5.4 is in Alpha until 2027-02-03, re-check the release notes and diff `source/blender` at Beta cut. Changes already landed on `main`:

| Area | Change in 5.4 (commit / PR) | Impact on `ba` |
|---|---|---|
| **C API / RNA** | `StringProperty(subtype='BYTE_STRING')` requires `bytes` (`14e5895e30`). | Verify `ba_shim_rna.cc` string/byte-string properties if exposed. |
| **Custom properties** | New custom properties for curve mappings, curve profiles, color ramps (`f6532f2ae7`). | Check `idprop_with_ui` (`ba_shim.cc`) & `ba_rna_idprop_*` (`ba_shim_rna.cc`); return `nullptr`/skip unsupported subtypes cleanly. |
| **Constraints / RNA funcs** | `constraints.remove_constraints(indices)` on `Object` and `PoseBone` (`59f2618675`). | Exposed automatically by `ba_shim_rna.cc` type reflection; check array-of-int parameter marshalling. |
| **Animation & layered actions** | **`FCurve.is_valid` deprecated — always returns `true` (`60e13ee8ee`);** use `path_resolve` to check validity. New animfilter system (`f0d44b61dd`). `Use Scene Strip Range` playback default on (`f837d2ede0`, `a614387ff5`). `nla_tracks[].strips.new_sound` (`bfd982cce6`). | Audit `FCURVE_DISABLED` checks in `ba_shim_health.cc:75`, `ba_shim_anim.cc:124`, `ba_shim_rna.cc:1060,1156` (verify `DRIVER_FLAG_INVALID` still tracks invalid drivers). Confirm `Use Scene Strip Range` does not break scenes with VSE strips. |
| **Depsgraph** | No breaking public `DEG_*` removal listed yet. | Re-verify `DEG_id_tag_update`, `DEG_relations_tag_update`, `DEG_get_evaluated_id` headers at Beta; `scene_overview` uses `ANIM_action_legacy.hh` (`fcurves_all`) — check if removed/renamed. |
| **Compositor** | RGB Curves CPU evaluator aligned with GPU/GN/Shading (`402fac6375`). Blur `Fast Gaussian` new algorithm & default (`PR#164496`). Repeat Zones (`ba44329782`, `db56d72354`), Closures / `Evaluate Closure` (`07dc1ae774`, `7fe41fced4`), `Adapt To Render Scale` (`0506bcdae0`). | Check pixel diffs on compositor tests. Update `ba_shim_health.cc` compositor tree walk if `CompositorNodeImageCoordinates` / `ImageInfo` inside Repeat Zones or Closures need traversal. |
| **Cycles** | `Max Bounces -> Volume` default raised **`0 → 4`**. | New scenes with volume haze (e.g. `murk.blend` if rebuilt, or fresh `session.reset`) may render brighter/noisier; verify stock-comparison tolerances. Check precompiled CUDA/OptiX kernel names under `5.4/scripts/addons_core/cycles/lib`. |
| **EEVEE / Shaders** | Oren-Nayar `Diffuse Roughness` (`#164731`), Microfiber `Sheen` (`#166354`), transparent shadow optimization (`#166584`), OpenPBR node (`PR#167100`), lightprobe volume baking fix (`#167773`). | High likelihood of minor context/API drift in `eevee_material.cc` and `gpu_material.cc` patch hunks. Re-verify `gpu_render_matches_stock`. |
| **Core / Blendfile & Assets** | Smaller `.blend` files for few datablocks (`d374e6dfb0`). Append renamed `Localize All` → `Make Linked Local`; **linked packed data no longer localized on append** (`#163799`, `295a5e3fc4`). Light `type` supports library overrides (`e8a26b3604`). | Verify `crates/ba-commands/src/blend_digest.rs` `parse_blocks` still parses 5.4 `.blend` headers/SDNA byte-for-byte. Verify `ba_shim_library.cc` `BLO_library_append_*` flags and packed-data append tests (`asset_library.rs`). |
| **Export (glTF / FBX)** | glTF `KHR_node_visibility` (`678c57badc`), Gaussian Splats (`5e05646457`), crash/UV/visibility fixes. FBX new `Auto Bone Orientation` default (`PR#166619`, `PR#167229`). | Check `asset.export` tests (`rs12_bake_assets.rs`, `capability_inventory.rs`). |
| **`_bpy_types.py`** | Python-defined members mirrored in `crates/ba-commands/src/handlers/script.rs` (`BPY`, the builtin module "bpy"). | Diff `scripts/modules/_bpy_types.py` `v5.3.0..5.4` at rebase time (see §4). |

## 3. Patch Anatomy & Shrink Strategy

`patches/blender-5.3-ba-lib.patch` breaks into two parts:
- **12 new files** (`source/creator/ba_shim*.{cc,h,hh}`): **+12,511 lines** — zero merge conflicts against stock Blender, only API compile checks.
- **14 touched stock Blender files**: **+466 / −53 lines** total:

| File | Delta | Role | 5.4 conflict risk |
|---|---:|---|---|
| `CMakeLists.txt` | +1 | `WITH_BLENDER_AGENT_LIB` option | Low |
| `source/creator/CMakeLists.txt` | +36 / −1 | Build `libblender_agent.so`, compile `ba_shim*.cc` | Low |
| `source/creator/creator.cc` | +41 / −19 | Headless library init/shutdown entry points | Medium (19 hunks) |
| `source/creator/symbols_unix.map` | +2 | Export `ba_*` symbols | Low |
| `intern/cycles/blender/CCL_api.h` | +10 | `CCL_DeviceEntry` + `CCL_available_devices` | Low |
| `intern/cycles/blender/python.cpp` | +35 | Enumerate CPU + chosen GPU backend devices | Low–Medium |
| `intern/cycles/scene/geometry.cpp` | +4 | Recompute `has_sss` in `device_update_preprocess` for persistent data | Low (check if fixed upstream) |
| `source/blender/render/RE_pipeline.h` | +9 | `RE_MarkHeadlessSceneMutated`, `RE_RenderFrameList` decls | Low |
| `source/blender/render/intern/engine.cc` | +37 / −3 | Headless persistent-data depsgraph reuse + mutation hook | Medium |
| `source/blender/render/intern/pipeline.cc` | +100 | `RE_RenderFrameList` batched frame-list render | Low (append-only block) |
| `source/blender/draw/engines/eevee/eevee_instance.cc` | +26 | Call `GPU_materials_prepare_parallel` / `clear_prepared` | Medium |
| `source/blender/draw/engines/eevee/eevee_material.cc` | +45 / −5 | Shading-first pass flag reuse (skip 3× node-tree inline) | **High** (active 5.4 EEVEE work) |
| `source/blender/gpu/GPU_material.hh` | +2 | Parallel material prep declarations | Low |
| `source/blender/gpu/intern/gpu_material.cc` | +118 / −25 | `GPU_materials_prepare_parallel` worker pool | **High** (largest stock hunk) |

**How to rebase & shrink the patch each release:**
1. **Separate shim sources from stock patches:** move `ba_shim*.{cc,h,hh}` into a tracked repo directory (e.g. `shim/`) copied/symlinked by `tools/build-blender.sh`, leaving `patches/blender-<ver>.patch` strictly the ~460 lines touching stock Blender. Diffs and reviews shrink ~27×.
2. **Split stock hunks into a topic series** (6 tiny patches via `git format-patch` / `git rebase --onto`):
   - `01-shared-lib-target` (`CMakeLists.txt`, `source/creator/{CMakeLists.txt,creator.cc,symbols_unix.map}`)
   - `02-cycles-device-list` (`intern/cycles/blender/{CCL_api.h,python.cpp}`)
   - `03-cycles-persistent-sss` (`intern/cycles/scene/geometry.cpp` — drop if fixed upstream)
   - `04-headless-persistent-render` (`render/RE_pipeline.h`, `render/intern/engine.cc`)
   - `05-render-frame-list` (`render/RE_pipeline.h`, `render/intern/pipeline.cc`)
   - `06-eevee-parallel-mat-prep` (`gpu/GPU_material.hh`, `gpu/intern/gpu_material.cc`, `eevee/{eevee_instance,eevee_material}.cc` — re-benchmark on 5.4; drop if upstream shader prep closes the gap)
3. **Upstream candidates** (shrink patch permanently): `03-cycles-persistent-sss` (4-line bug fix), `06-eevee-parallel-mat-prep` (generic speedup), `02-cycles-device-list` (headless preference population).
4. **Drop legacy shim includes** (`ANIM_action_legacy.hh` in `ba_shim_extra.cc`) in favor of `animrig::fcurves_for_action_slot` before Blender removes legacy wrappers.

## 4. Migration Steps (Single Isolated Lane)

All hardcoded version/pin sites today:
- `tools/build-blender.sh` (`BLENDER_TAG`, `BLENDER_COMMIT`, precompiled lib branch `blender-v5.3-release`, patch filename, `5.3/scripts/addons_core/cycles/lib`)
- `~/work/ba-shim-wt.sh` (`PIN`, `PATCH`) — consolidate both scripts to read one version file (e.g. `BLENDER_VERSION` containing `tag`, `commit`, `major_minor`, `lib_branch`, `patch`).
- Tests: `crates/ba-commands/tests/skeleton_in_process.rs:34`, `crates/ba-daemon/tests/rs15_daemon.rs:211` (replace hardcoded `.starts_with("5.3")` with expected major.minor from env/constant).
- Docs: `README.md`, `crates/ba-spec/src/guide.md`, `.opencode/skills/blender-agent/SKILL.md`, `crates/ba-spec/src/specs/session.rs:44`, `crates/blender-sys/src/lib.rs:1`.

**Execution sequence:**
1. **Fetch Blender 5.4 & precompiled libs:** fetch `origin` in `~/src/blender`; clone `lib-linux_x64` (`main` for Alpha, `blender-v5.4-release` for Beta) alongside `5.3` libs (do **not** overwrite `5.3` libs or `~/opt/blender-agent-lib` yet).
2. **Create lane:** new lane `~/src/ba-lanes/blender-5.4` checked out at pinned 5.4 commit; apply `01..06` stock hunks via `git am -3` (resolve conflicts hunk-by-hunk) and drop in `ba_shim*.{cc,h,hh}`.
3. **Build & link:** compile `libblender_agent.so` in `~/src/ba-lanes/blender-5.4/build`; copy/build 5.4 Cycles CUDA/OptiX kernels; verify `nm -Du libblender_agent.so` has zero non-weak undefined Blender symbols.
4. **Update `ba_shim*` for 5.4 API changes:** fix compile errors, audit `FCURVE_DISABLED`/`DRIVER_FLAG_INVALID`, `idprop_with_ui`, `BLO_library_append_*`, `ANIM_action_legacy.hh`, and `blend_digest.rs` on a 5.4-saved `.blend` (and verify `.blend` forward-compatibility loading existing 5.3 diorama assets!).
5. **Re-sync `_bpy_types.py` closure:** run `git -C ~/src/blender diff v5.3.0..<pin> -- scripts/modules/_bpy_types.py`; inspect every added/changed/removed property or method on data classes (`Object`, `Collection`, `Bone`/`PoseBone`/`EditBone`, `BoneCollection`, `Mesh*`, `NodeSocket`, `Library`, `Texture`, `Material`/`Light`/`World`, `Context`); mirror updates in `crates/ba-commands/src/handlers/script.rs` (`BPY`) with tests in `audit_bpy_types.rs`.
6. **Check stock Blender 5.4 binary:** install portable 5.4 beside `~/opt/blender` (`BA_STOCK_BLENDER`) so `gpu_render_matches_stock` compares 5.4 vs. 5.4 (not 5.4 vs. 5.3).
7. **Run full gates against the lane lib** (`BLENDER_AGENT_LIB_DIR=~/src/ba-lanes/blender-5.4/lib`):
   - `cargo fmt --all -- --check` & `cargo clippy --workspace --all-targets`
   - `cargo test --workspace -- --test-threads=1`
   - `(cd tear && cargo test -- --test-threads=1)`
   - All `#[ignore]`d GPU tests (incl. `gpu_render_matches_stock`, Cycles OPTIX + CPU admission, persistent data)
   - Re-measure `eevee_material` / `gpu_material` parallel prep win on 5.4 (drop hunk `06` if redundant).
8. **Release via `~/work/ba-release.sh`** (never `--force`); keep previous 5.3 lib snapshot in `~/opt/blender-agent-lib.prev` (and tagged copy `~/opt/blender-agent-lib-5.3.0`).
9. **Re-run acceptance measurement & real-use audit:**
   - Re-run fresh-agent Build (a) + Edit (b) CLI vs. MCP matrix (`gallium-cli`, `opus-{cli,mcp}`, `neon-{cli,mcp}`) against `office.blend` — compare calls, wall time, `ba` time, tokens, zero builder scripts, zero silent failures against Round 2 (`7d2e314`).
   - Run a short real-use audit on the first production round on 5.4 (error rate per `ba` call, `is_blank`, compositor/volume look drift on `office`/`office_night`/`murk`).

## 5. When to Move & Ongoing Tracking Rule

- **5.4 move target: 2027-02-03 (5.4 Beta cut, `blender-v5.4-release`).** Beta freezes features, RNA names, and `.blend` format changes.
- **Is moving earlier on an Alpha snapshot reasonable?**
  - **Only if** Ryan's Cycles patches or a required 5.4 feature cannot wait until February — and only on a **pinned, named Alpha commit** (never floating `main`), with precompiled `lib-linux_x64` pinned to the same date, and a separate production-ready `.blend` backup (5.4 Alpha `.blend`s can break backward-read in 5.3).
  - For active film production without a 5.4 blocker, stay on `v5.3.0` until Beta; do a single dry-run rebase spike in mid-January 2027 to surface conflicts early and land patch separation (`shim/` + `01..06`).
- **Rule for every subsequent Blender release (`5.5`, `5.6`, …):**
  - One pinned version file (`BLENDER_VERSION`) drives `build-blender.sh`, `ba-shim-wt.sh`, and version assertions (single switch).
  - Open the upgrade branch within **1 week of Beta**; land on `main` within **2 weeks of final Release** once all gates (workspace, `tear`, GPU + stock comparison, fresh-agent matrix) are green.
  - Pick up `.x` bugfix releases (`5.4.1`, `5.4.2`) within **1 week** (fast patch re-apply, zero API churn).
  - Maintain only **one** active Blender version on `main` (no dual-version `#ifdef` branches in `ba_shim*`).

## 6. Ryan Vogel's Cycles Work (Integration Plan)

Source: Ryan Vogel (Anomaly), local Blender 5.4 build on Apple M5 Ultra (code not yet shared). Reported fixes:
1. 300-shader cap on Metal sorting *(Metal-only)*
2. Shadow-ray writes folded into the intersect kernel *(check backend scope)*
3. Drain compaction *(likely shared integrator/scheduler — check CUDA/OptiX)*
4. Right-sized GPU pools *(likely shared device/queue memory — check VRAM on RTX 5090 32 GiB)*
5. Upstream volume bug causing 7 GPU drains per volume frame (8.5× on F-22 test) *(likely shared integrator — high value for CUDA/OptiX & `murk.blend`)*

**Integration workflow once shared:**
- **Isolate per fix:** import as separate commits/patches under `patches/cycles/` (one patch per optimization, never one blob) on top of the pinned 5.4 commit, referencing Ryan's commit hash and benchmark claim.
- **Classify by backend:**
  - *Shared (`intern/cycles/integrator/`, `kernel/`, `scene/`, `device/gpu/`):* apply on Linux CUDA/OptiX build first, verify GPU gate (`cycles_persistent_material`, `cycles_persistent_settings`, `gpu_cycles_device`, `gpu_cycles_default_device`, `gpu_render_matches_stock`, `warm_cold_render`), and measure volume + diffuse render time & pixel delta against stock Blender 5.4 on RTX 5090 (before/after wall ms, max LSB diff, VRAM peak).
  - *Metal-only (`intern/cycles/device/metal/`, `kernel/device/metal/`):* gate on `macbook-m5` / `macbook-m4` once macOS `libblender_agent.dylib` builds (`notes/PLATFORMS.md`); verify zero compile impact on Linux CUDA/OptiX.
- **Licensing:** `intern/cycles/` is **`Apache-2.0`** (verified in `intern/cycles/scene/geometry.cpp`; combined `libblender_agent.so` linking Blender stays `GPL-3.0-or-later`). Keep `Apache-2.0` SPDX headers and standalone commits inside `intern/cycles/` so patches remain cleanly upstreamable to Blender / standalone Cycles without GPL contamination.
- **Upstreaming:** submit the volume drain bug fix (item 5) and backend-agnostic fixes (items 2–4) upstream to `projects.blender.org/blender/blender` PRs immediately after verification; drop each local `patches/cycles/` file as soon as the pinned Blender commit contains it.

## 7. Risks & Go-Back Path

| Risk | Likelihood | Mitigation |
|---|---|---|
| `.blend` format drift (`d374e6dfb0`) breaks `blend_digest.rs` | Medium | Run `session_digest`, `shot_digest`, `digest_fields`, `rs10_snapshots_diff` on 5.4-saved files first; keep 5.3 asset copies untouched until verified. |
| Cycles volume bounce default `0 → 4` / EEVEE BSDF updates shift existing film looks | Medium | Explicitly author `cycles.volume_bounces` in look `.blend`s before cutover; run before/after visual contact sheets on `office`, `office_night`, `murk`. |
| `eevee_material.cc` / `gpu_material.cc` patch conflicts | High | Isolate as `06-eevee-parallel-mat-prep`; re-benchmark without it before spending time resolving complex conflicts. |
| `FCurve.is_valid` deprecation hides broken curves | Low–Medium | Verify `DRIVER_FLAG_INVALID` vs. `FCURVE_DISABLED` in `ba_shim_health.cc`; use `RNA_path_resolve` if `FCURVE_DISABLED` stops being set. |
| Alpha instability (if moving pre-Beta) | Medium–High | Default to Beta (2027-02-03); if Alpha needed, pin commit + freeze `lib-linux_x64` + keep 5.3 rollback artifacts. |
| Running daemons hold old 5.3 `.so` across cutover | High | `daemon_stale` mismatch reporting flags every response immediately; save and run `ba daemon restart --session <name>`. |
| Ryan's Cycles kernel changes diverge visually on OptiX | Low–Medium | Test each patch individually against stock 5.4 (`gpu_render_matches_stock` + volume scene); drop/flag any patch failing parity. |

**Go-back path (verified, zero data loss):**
1. Keep git tag `blender-5.3-last` on `main` immediately before merging the 5.4 switch, and keep `~/opt/blender-agent-lib-5.3.0` + `~/src/blender/lib/linux_x64` (5.3) on disk until one full production round succeeds on 5.4.
2. Back up any `.blend` saved under 5.3 before overwriting it from 5.4 (forward-save risk during Alpha/Beta).
3. To roll back `ba`: `git revert` (or reset a branch to `blender-5.3-last`), swap `~/opt/blender-agent-lib` symlink/copy back from `~/opt/blender-agent-lib-5.3.0`, run `~/work/ba-release.sh` (runs 5.3 GPU gate), and restart running daemons (`ba daemon restart --session <name>`).