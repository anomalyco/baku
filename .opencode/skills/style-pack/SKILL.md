---
name: style-pack
description: Build, extend or review a style pack (a "style kit" in a shared kit's `styles/`) that agents use to make films in one consistent look - the library, figure skin, motion helper, set materials, controls, demo build.py, render recipe, README with measured costs, tests and lab stage, and how it plugs into the shared kit (rig, scene, materials, helpers) by registration. Use when inventing a new style, deciding what belongs to a style and what to a scene, adding a look variant, escalation knob or scene building block to an existing one, changing shared kit code that styles depend on, or making a film in a pack with Baku (fast path, per-shot review at strip size, production template, sound cue sheet). Generic: no style, story or production content.
---

# Style packs

A **style pack** is one folder that gives any agent a finished look: build a scene in it in minutes, render it headless in under a minute, and hand the saved `.blend` to the next agent without anything silently breaking. This skill is how to build one, extend one and use one. It was distilled from six packs built in two days (three of them invented from scratch by one agent and then extended) and from an analysis of 40 agent-hours of scene building. Every rule says why; the references hold the evidence and the detail.

Load your kit's base skill first (craft, kit APIs, API pitfalls, costs), and the `baku` skill for driving Blood through Baku (`ba`: sessions, Blood scripts, renders, the GPU queue). Use a separate Blender for `build.py` and system Python for kit tools; `ba run` compiles and runs `*.blood` scripts. Paths below are relative to the kit root; module and tool names (`bkit`, `scenekit`, `tools/build_digest.py`, ...) are examples of a kit's parts: use your kit's own.

## What a pack is, and what it is not

| Layer | Holds | Never holds |
|---|---|---|
| **Shared craft** (base skill + shared kit `lib/`, `tools/`) | Rig, curves and bake, face controls, shots and framing, lighting modes, materials helpers, driver audit, encode and strip tools | A style's name, palette, materials or imports of style code |
| **Style pack** (`styles/<style>/`) | The look recipe and its render settings, the figure skin, the motion helper, set materials, set and prop builders in the style, generic scene blocks (lights that belong to objects, surface layers, local atmosphere), opt-in knobs, demo, render recipe, README with costs, tests, optional lab stage | A story, a character's name, a production's set or keys, a named setting or mood, a frame-wide grade |
| **Production** (`productions/<film>/`, local, git-ignored) | `build.py`, keys, cut list, in-world app or sign content, `README.md`, `sound.md`, `timing.json`, deliverables | Copies of pack or kit code |

Why: style code that crept into shared code had to be moved out again in three commits (face adapters, lab stages, set materials, walk-style and shading-mode names), and per-production prop modules got baked to one style's materials, so no other style could reuse them (`references/anatomy.md`). A production that needs something the pack cannot do adds it **to the pack** as a generic opt-in control, shows it in the demo and documents it; it never forks the pack.

**The style is the look, not the place.** Figure construction, materials, camera and lens feel, render settings, colour handling and optional content controls are the style. What a scene contains, what state it is in and how it is lit belong to the scene, which builds them from the pack's blocks (`references/scope-and-blocks.md`). Why: one dial that bundled dirt, haze and a grade into a "look" assumed one kind of place; it was sent back in review, and the rework cost a full run and two re-rendered films.

## Rules

Ranked by how much time they saved or would have saved.

**Structure**

1. **One folder, fixed parts.** `<style>lib.py` (setup, palette, materials, shapes, set pieces, light, camera, key helpers), a figure file, a motion helper (`Take`), `set_materials.py`, `biped_skin.py`/`face_adapter.py` when the style uses the kit's puppet or face controls, a demo `build.py`, `render.sh`, `README.md`, `tests/`, optional `lab_stage.py`. Why: agents read 10–23 calls before writing a line, and 24 % of all calls were reading docs and source; a known shape is found, not searched (`references/anatomy.md`).
2. **Plug into the kit by registration, by name, lazily.** The kit loads `styles/<name>/<interface>.py` on first use (`register_skin`, `register_adapter`, `register_set_materials`, `style_stage`). Shared code never imports a style and uses neutral names (`lit`/`band`, `plain`/`pushed`). Why: a new style then needs no edit to `lib/`, and an unknown style fails with a clear error instead of a half-styled scene.
3. **The README is the API index.** Look recipe, files table, every control with its range, the render command, a **measured cost table**, staging rules that came out of use, and honest weaknesses. Why: agents re-learned 1.5k–13k-line kits by reading source; story agents handed a pack with this README, its demo and one earlier production as a template built finished films without asking for a single kit change.

**Controls**

4. **Every animatable idea is a named custom property on a `CTRL_*` object** (default, range, description), and everything below it is driven by **simple-expression drivers only**. Check `non_simple 0`, `invalid 0` after every build. Why: `--factory-startup` turns Python auto-exec off and any other driver fails silently; with simple drivers a saved `.blend` renders anywhere without Python.
5. **Add controls before the first depsgraph update, or tag the owner and revalidate.** Python writes to a property need `owner.update_tag()` too. Why: a property added after evaluation is missing from the evaluated copy; its drivers read 0 and stay dead (lights sat at their pivot inside a head). Reproduces in stock 5.3.
6. **Anything with time is baked keys; drivers only map.** Springs, overshoot, ballistic drops, twitches: compute in Python, bake on the pack's stepping. Set interpolation per key. Why: drivers cannot remember, and headless `keyframe_insert` writes Bezier, so holds drift.
7. **New knobs are opt-in with identity defaults, and the demo proves it.** After every pack or kit change, rebuild the demo on old and new code and compare datablock digests (`tools/build_digest.py`; or decoded pixels on 4–8 frames in the same render path, PSNR inf). When the default is meant to improve, the digest diff records what moved and why; it does not forbid the change. Why: this is how a family of variants and a glyph change landed without moving a single frame of earlier films whose sound was already cut to frame.
8. **A look family is one dial per axis, not a fork and not a bundle** (`references/controls.md` "Escalation knobs"). A dial scales one axis from 0, the existing look (e.g. how far every lit material made after the call is graded), and leaves emissive and accent materials ungraded so screens and story props stay readable. A dial that also brings a lighting set-up, a frame-wide grade and surface dirt is a setting in disguise: split it into blocks (rule 15).

**Legibility**

9. **Judge everything at strip size and count pixels.** Text needs ~7 px of cap height to read at all and ~10 px where a 5/S, 8/B or 1/I carries meaning; draw ambiguous glyphs as geometry in the pack (`references/controls.md` "Text and UI"). Why: "1 KB" read as "I KB" at strip size and forced a pack change, rebuilds and re-renders of every affected film.
10. **Light the action, not the room.** In dark or tinted variants, put a pale practical key where the story happens; keep coloured light for walls. Why: colour contrast vanishes under coloured light (a red prop on a red-lit floor disappeared), and a darker, dirtier variant of one pack was rejected in review as too dark.

**Cost**

11. **Measure, then write it down.** Build seconds, objects, drivers; per-frame time split into first frame (compile) and steady, per size and samples; GPU minutes per production; whether the card was shared. Why: the packs range from 13 ms to 449 ms a frame, a cold shader compile costs 6–181 s, and shared-card numbers are about twice the idle ones. Without the table nobody can choose (`references/costs-and-tests.md`).
12. **Fix the sample count and the stepping in the build script; don't search them.** A noisy frame means less haze or more light, not more samples. Render only distinct drawings: on 2s or 3s, `frame_step` equal to the stepping, holds started on frame 1 of each step.

**Use**

13. **Agents use the fast path** (`references/agent-workflow.md`): build the `.blend` with `build.py` in Blender, open it once in a named Baku session, check it with `scene.validate`, inspect with `scene.object_inspect` instead of probe scripts, snapshot before risky edits, review per shot at strip size, render with `render.sequence` and wait with `job.wait`. Why: 19 % of active agent time was `sleep` polling (198 calls, 0 uses of `job.wait`), and about 30 probe scripts re-implemented `object_inspect`.
14. **Place by measurement, not typed coordinates.** Measure figure and prop sizes, frame cameras from the measured frame height, and use spatial queries where available. Why: production builds held 25–246 hand-typed xyz tuples each, and cameras were retuned 2–5 times after sheets.

**Scope and reuse** (`references/scope-and-blocks.md`)

15. **Scenes are built from blocks, not moods.** The pack offers small, orthogonal, generic blocks in three families: lights that belong to objects plus one key/fill balance, surface layers for any object or material, and local atmosphere in a box. Each has a controller, one short example in the README, identity when unused, and is safe to rebuild in a live session. No named setting, no mood preset. Why: a place is the scene's choice; a preset serves one place and is copied, a block is composed.
16. **Colour never comes from a frame-wide grade.** Tint comes from the scene's lights (a warm practical against a cool, low fill); a dim scene is the balance turned down, not darker or greyer materials. Check mean luma, black level and a chroma measure against the pack's reference films. Why: two films that met a brightness band under a frame-wide effect measured three times the black level and about a third of the colourfulness of the same films rebuilt from lights.
17. **Prove reuse before calling a pack done:** two or three unrelated settings from the same blocks, as plain calls in the demo. A block that needs a parameter only one setting uses is not generic yet.
18. **Define the pack for the next agent, in files that are checked:** a starter card generated from the code, a production template on the pack's own setup with a test that builds it, framing and readability rules as data, digests for every opt-in control, and "B built after A in one session equals a fresh B".

## Build a new pack

1. **Write the look as decisions first:** engine and samples, view transform, palette, line or no line, light count and kind, stepping and fps, figure design, motion character (eased, sprung, popped), what the camera may do. Each decision gets one line in the README "Look".
2. **Library skeleton:** `setup(scene)` sets every render setting the look needs (size and samples live in the file when they are part of the look); palette and material constructors; shapes; set pieces taking material roles; light and camera on controllers; key helpers; `finish()` that applies stepping and `frame_step`.
3. **Figure:** skin the kit's rig (`rig.build_rig` + `bind_rigid`/`bind_weighted` + `drive` + `add_controls`), or register a `biped_skin.py` if the kit puppet fits. Face controls on the same controller.
4. **Motion helper:** a `Take` with `pose`, the style's move verbs and `bake()`; hands in body space, keyed after the body.
5. **Set materials:** `set_materials.py` mapping scenekit roles to the style's materials, so scenekit rooms and props take the look.
6. **Demo `build.py`:** one set, one or two figures, one cut, every main control used once, and two or three recipes in unrelated settings behind a flag (rule 17). It is the regression test and the template productions start from.
7. **Render recipe:** `render.sh` that builds, renders through Baku (`ba` queues it for a GPU slot itself), and encodes (nearest-neighbour scale when the look needs it). Cycles packs set `scene.cycles.device = 'GPU'` in `setup()`, next to the engine (Baku never sets it, and a fresh scene says `CPU`).
8. **Measure and write the README**, then tests (`references/costs-and-tests.md`), then generate the starter card and the index and give the production template the pack's own setup (rule 18), then commit only the pack.

## Extend a pack

- Add a control or a knob as opt-in, defaults identity, documented with its range and measured cost, shown by a demo flag (`build.py -- --<knob> 0.6`).
- A production that wants a place or a mood gets blocks, not a preset: add the missing generic block (a kind of light, a surface layer, a local effect) and write the place as plain calls in the production.
- Rebuild the demo and prove the default look unchanged (rule 7). Run the pack's tests and, for shared code, every pack's demo.
- Bugs found by production agents (a bake that divides by zero on two keys in one frame, a hop helper whose settle keys fall into the next hop, a silently clamped turn control) go into the pack with a test, or into the README's weaknesses until fixed.

## Before pushing a pack or kit change

- [ ] Demo builds; `non_simple 0`, `invalid 0`, `scene.validate` 0 errors.
- [ ] Demo digest (or decoded pixels, same path) matches the previous code, unless the change is meant to move it; then the README and the commit say what moved and why.
- [ ] New blocks: generic target and name, one example each in the README, two unrelated settings built from them, "B after A equals a fresh B" tested; no named setting, no frame-wide grade.
- [ ] Generated pages are fresh: `python3 -I tools/style_starter.py --check`, `python3 -I tools/kit_index.py --check`.
- [ ] Unit and bpy tests pass (`tests/`; shared: `lib/*/tests/`).
- [ ] Shared code changed: every pack's demo rebuilt at least as a preview; no style names in `lib/`.
- [ ] README controls, cost table and weaknesses updated; numbers dated, card shared or idle.
- [ ] No production content, renders, frames or `.blend` files in git.
- [ ] A lesson appended below if anything surprised you.

## Baku fast path

The `baku` skill is how to drive Baku; these are the commands a pack's work uses. `ba describe <cmd>` prints a command's signature and an example (`--full` the full contract).

- **Health after a build:** `scene.validate` (drivers, dependency cycles, missing images or materials, zero scale) and `scene.object_inspect {name, frame}`, which lists each driver's variables and targets. Keep `bkit.audit_drivers()` in the build for non-simple expressions.
- **Markers and shots:** the build writes the cut list as timeline markers bound to cameras; `scene.inspect` lists the markers and the shots they define. `render.contact_sheet {shots: true, preset: 'scene', path}` renders one tile per shot (`per_shot: 3` for a row of three), cached per shot, so a re-run renders only the shots that changed; `render.sequence` with the shot's `frame_start`/`frame_end` re-renders one shot.
- **Spatial queries, no render:** `camera.project {camera, objects, frame_start, frame_end, exact: true}` (in frame, cropped edges, coverage over the shot; project mesh parts, not a rig's armature bounds), `camera.fit {objects, fill: 0.6}` (dry run; `apply: true` writes), `scene.overlaps {against, exact: true}`.
- **GPU admission:** Baku queues every GPU render for a machine-wide slot (`gpu_wait_ms` in the result). Run renders directly, never inside a GPU gate or lock script, and don't stop and restart sessions around renders.
- **Jobs:** run `render.sequence` with `background: true` from the CLI or MCP. Call `job.wait {job_id}` once with the returned ID; it waits until the job ends.
- **Several agents on one film** (director, shots, sound): hand work over with `ba task`, `ba put`, `ba wait` and `ba status` (baku skill, "Multi-agent productions"), never by polling files.

## References

- `references/anatomy.md`: folder layout, each file's job, kit registration interfaces with skeletons, README template.
- `references/scope-and-blocks.md`: style or scene, the three block families, rules for a block, colour without a grade, the reuse test, what defines a pack for reuse, what not to do.
- `references/controls.md`: control design, escalation knobs, text and UI in-world, glyph collisions.
- `references/costs-and-tests.md`: how to measure, the cost table, demo regression, unit and bpy tests.
- `references/agent-workflow.md`: the fast path with Baku, the review loop at strip size, the production template (cut list, shots, `timing.json`, `sound.md`).
- `references/pitfalls.md`: traps with evidence.
- `references/lessons.md`: the dated log. Read it before building; append to it before reporting.

## Lessons

Every run that builds, extends or uses a pack appends to `references/lessons.md` before it reports: `### YYYY-MM-DD · <pack or "kit" or "workflow"> · title`, then **What happened** (the frame, number, call), **Rule**, **Where** (the file changed to carry it, or "not yet"). If a lesson changes a rule, change the rule here in the same commit. A lesson that turns out wrong stays, with a dated line saying what replaced it. Never upgrade a research claim to a fact: tag it as the base skill does (`[lab]`, `[sourced]`, `[unverified]`).
