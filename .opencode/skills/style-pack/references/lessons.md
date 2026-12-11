# Style pack lessons

Read this whole file before building or extending a pack. Append before you report.

**How to add an entry**

- Newest at the bottom. Heading: `### YYYY-MM-DD · <pack, "kit" or "workflow"> · short title`.
- Three parts: **What happened** (concrete: the frame, the number, the call or tool), **Rule** (what to do from now on), **Where** (the file of this skill, the pack or the kit changed to carry it, or "not yet").
- Review feedback goes in verbatim where short, marked as a quote.
- If the lesson changes a rule, change the rule in `SKILL.md` or a reference in the same commit. This file is the history; the rules are the other files.
- A lesson that turns out wrong stays: add a dated line under it saying what replaced it.
- Say the machine, engine and whether the GPU was shared for every time. Tag claims as the base skill does; never upgrade a research claim to a fact.

Seeded from the packs built on 2026-12-04 to 2026-12-06 (RTX 5090, Blender 5.3.0, EEVEE on Vulkan, Cycles on OptiX).

---

### 2026-12-04 · kit · A seed hunt and 12 minutes of Cycles for 7.5 seconds

**What happened.** Before any pack existed, a desk scene with a rigid-body collapse was searched over 370 parameter sets (555 files) and rendered in Cycles at about 6 s a frame: 11 min 44 s for 7.5 s. Every pack since renders the same length in under 1.5 min, with every motion exact and re-timeable.
**Rule.** No simulation seed hunts, no sample searches. Fake events with controls and baked keys; fix the samples in the build script.
**Where.** SKILL.md rule 12; `references/costs-and-tests.md`.

### 2026-12-05 · kit · Procedural beat image textures

**What happened.** Three packs were allowed image textures, physics, Geometry Nodes and Cycles and used none: procedural shaders gave the surface detail at zero load time, recolour through one argument and animated where a baked image cannot. Builds took 0.1–0.22 s.
**Rule.** Start procedural; use an image only for a surface that cannot be faked, with its source and licence in the README.
**Where.** `references/anatomy.md` (library holds the materials).

### 2026-12-05 · kit · Simple drivers make a saved file portable

**What happened.** Headless `--factory-startup` turns Python auto-exec off; non-simple drivers then did nothing, silently. With simple drivers only, saved files rendered in plain Blender chunks and in Baku workers.
**Rule.** Simple expressions only; audit after every build; non-simple must be 0.
**Where.** SKILL.md rule 4; `references/controls.md`.

### 2026-12-05 · kit · Controls added late are dead controls

**What happened.** Controller properties added after the first depsgraph update were missing from the evaluated copy; drivers read 0 (lights at their pivot inside a head). Reproduced in stock 5.3.
**Rule.** All controller properties first, or tag and revalidate.
**Where.** SKILL.md rule 5; `references/pitfalls.md`.

### 2026-12-06 · kit · Style code out of shared code

**What happened.** Face adapters, lab stages, set materials and style-named modes lived in `lib/`; a new style could not plug in without editing shared code, and the generic puppet was documented as style-agnostic while supporting only two skins. Three commits moved them to `styles/<name>/` files loaded by name and renamed the modes `lit`/`band` and walk styles `plain`/`pushed` (old names deprecated).
**Rule.** Registration by name, lazy loading, no style imports or names in `lib/`.
**Where.** `references/anatomy.md` "Kit interfaces".

### 2026-12-06 · workflow · Three packs invented in one day; where the base fell short

**What happened.** One agent invented three packs from scratch, on different engines and steppings, and made one film in each. Helped: the rig and `drive` conventions, simple drivers, `scene.validate`, `render.sequence` timing. Fell short: the generic puppet only had two skins (every new pack skinned the rig directly), base references embedded per-style specifics, the plain-Blender chunk script bypassed Baku and the GPU gate, the encode tool had no nearest-neighbour scale, contact sheets ignored the scene's engine, Cycles guidance was thin (the device), zero-scale hiding had no hint, undocumented rig behaviour (hands in hips space, `sit` shift, `cog_x` clamp), and brightness flags fired on every intentional cut (231 of 420 frames in one film).
**Rule.** A pack ships its own render recipe through Baku; it documents its rig quirks in "Staging rules"; Cycles packs set `scene.cycles.device = 'GPU'` next to the engine in `setup()`.
**Where.** Fixed since: contact sheets use the scene engine and the suspect-frame heuristic is gone (Baku ea979f1); zero scale is an info note with a hint (0f4296f); encode gained `--scale N --nearest`. This skill: `references/agent-workflow.md`, `references/pitfalls.md`.

### 2026-12-06 · a pack · "1" read as "I" at strip size

**What happened.** Review: "it misreads at strip size." A payoff screen's "1 CHANGE" read "I CHANGE" because the built-in font draws 1, I and l alike. Measured collisions per cap height (`references/controls.md`); the 1 is now drawn as geometry in the pack, 5 offered as an option, demo pixel-identical. The same bug then appeared in a second pack ("1 KB" read "I KB") and was fixed there too, mid-production, with no frame moved.
**Rule.** Count pixels; draw ambiguous glyphs in the pack, not per film; meaningful 5/8/S/B at 10 px or more.
**Where.** SKILL.md rule 9; `references/controls.md` "Text and UI".

### 2026-12-06 · a pack · A variant family as one opt-in dial

**What happened.** Three films were wanted, each darker than the pack's original. Added one dial (`<dial>(amount, tint)`, graded at material creation, light defaults follow, emission and accent materials exempt), practical lights on controls, and opt-in pieces and figure controls. Demo pixel-identical at 0 on 8 frames (PSNR inf). Steps targeted mean-luma bands and measured 0.60 / 0.40 / 0.20. Per-frame cost unchanged (103–126 ms at 1280x720); builds grew to 1.5–8 s with up to 1,331 objects, mostly one object per drop.
**Rule.** Variants are a dial plus opt-in pieces with identity defaults and a measured target per step; never a fork.
**Where.** SKILL.md rules 7, 8, 10; `references/controls.md` "Escalation knobs".

### 2026-12-06 · a pack · Under coloured light, colour contrast goes

**What happened.** A red prop on a red-lit floor vanished; glossy materials glowed and made the darkest film's brightest frame the one full of them; point lights put hot spots on glossy floors.
**Rule.** Light the action with a pale key, keep coloured light for walls; check variant materials in the darkest step; `specular_factor = 0` on lights over glossy floors.
**Where.** `references/controls.md`.

### 2026-12-06 · workflow · Agents sleep, probe and re-read

**What happened.** Across 15 sessions (40 h): 19 % of active time in sleep/poll calls with 0 uses of `job.wait`; ~30 probe scripts for what `scene.object_inspect` returns; 0 snapshot calls; 24 % of calls reading source; 136 calls rebuilding and re-rendering a whole film for one change; 13 reinvented sheet/sequence scripts.
**Rule.** The fast path in `references/agent-workflow.md`; the README as the API index.
**Where.** SKILL.md rules 3, 13; `references/agent-workflow.md`.

### 2026-12-06 · workflow · Production agents found pack bugs and worked around them

**What happened.** Story agents hit a `ZeroDivisionError` when a motion helper keyed one control twice in a frame, hop settle keys landing inside the next hop (figure snapped to the floor mid-air), a turn control clamping silently at ±180, drops ignoring furniture, and a sequence helper writing null width/height/samples into `timing.json`. Each was worked around in the production and reported, none fixed.
**Rule.** Feed production bug reports back into the pack as a fix plus test, or as a README weakness until fixed.
**Where.** not yet (pack fixes pending); `references/costs-and-tests.md` "Tests".

### 2026-12-06 · a pack · A second look family as opt-in dials, proven with digests

**What happened.** Two more looks went into the pack as two dials, both 0 by default, next to the first. `tools/build_digest.py` on three scenes gave the same digests before the first edit and after each of five commits; the whole check (KIT_INDEX, three digests, four test files) takes about 15 s (linux, RTX 5090 shared with another agent, EEVEE). The demo has none of the new opt-in pieces, so a probe scene with every one of them once was written before the first edit; without it the change to a shared material helper would have been unproven.
**Rule.** Prove an opt-in dial with datablock digests, not pixel compares, on scenes that between them contain every piece the change touches. If the demo lacks a piece, write the probe scene first and take its digest before editing.
**Where.** The pack's README (one row per dial) and its bpy tests (51 checks); the probe scene is not in the kit yet.

### 2026-12-06 · kit · State that outlives a rebuild in a live session

**What happened.** In a persistent Baku session, a rebuild after a build with a look dial on left two World mist drivers pointing at the removed look controller (the build's health result and `scene.validate` both reported them), and a default build after that one kept the compositor effect, so the default frame came out hazy. Neither shows in a fresh `blender -b` run, which is how packs were tested until now.
**Rule.** Whatever a pack attaches outside its objects (World animation data, compositor effects, scene-level drivers) its `setup()` removes on every build. Test "B built after A in one session equals a fresh B".
**Where.** The pack's `setup()` clears its atmosphere; `rig.drive()` clears a kept owner's old driver variables; checks in the pack's bpy tests.

### 2026-12-06 · kit · Sizes in pixels must follow the rendered size

**What happened.** A look's soft blur was 2.5 px, fixed at build time for 1280 wide. The 640x360 review pass was twice as soft as the final, and the first review judged a softness the final did not have.
**Rule.** A size in pixels (blur, bloom radius, line width) is driven from the render resolution and its percentage, so a half-size review pass looks like the final.
**Where.** The pack's atmosphere builder (a driver on `render.resolution_x` and `resolution_percentage`).

### 2026-12-06 · workflow · Spatial checks belong before the final

**What happened.** One film's final was done at 20:51. `scene.overlaps` (exact) at 21:00 found both hands inside the desk top for a hundred frames (33 and 37 intersecting triangles at frame 445), unseen in 30 stills and three review passes. Cost: two builds, a re-render of frames 346 to 470 (10.6 s) and a splice. The other story ran the same check in its second review and found a file passing through a head before its final.
**Rule.** Run `scene.overlaps` exact on the contact frames (figure against furniture, held props against heads) in the same step as `scene.validate`, before the first sequence render. If a late fix only changes the tail of a film, render from the last cut before the change and compare a few frames before the change with the old ones to prove the splice (here 98 dB or better).
**Where.** The pack's README (staging rules) and the production template's `render.md` and loop in the kit that holds the pack; this skill's `references/agent-workflow.md` not yet.

### 2026-12-06 · workflow · A low-key look stays readable by lighting the action

**What happened.** Two films in a dirty, hazy, low-contrast look measured a mean luma a little over half of their pack's default and twice that of its darkest look, and still read in strip tiles 384 px wide. Four things did it: the depth haze starts behind the subject; the action has its own pale key; the faces are turned down from the look's full surface detail (at the full amount a face was noise at that size); and one small thing that had to be seen, a falling drop, got a bright material outside the grade, because the look's graded wet material went near-black at that size.
**Rule.** A low-key look gets its readability from lighting the action, not from overall brightness. Reduce surface detail until it reads at the smallest delivery size. Small elements that must be seen stay out of heavy grading.
**Where.** The pack's own README (its numbers, dial values and staging notes live there, not here).

### 2026-12-06 · a pack · A look dial that bundled light, grade and surfaces was a setting, not the style

**What happened.** A pack's look dial (one number that turned on a frame-wide compositor effect with haze, lifted blacks, drain, softening and a vignette, and stood for "dirty, damp, airless") was sent back in review: the same style must also hold a wet, mouldy basement, a water park in an office or a portal in a wall, so nothing about the place may be baked into it. A first replacement with four named moods was dropped after twelve minutes for the same reason. The dial and its compositor effect were removed and replaced by small blocks: lights that belong to an object (an object that is a lamp, a bulb, light through an opening) with one key/fill balance, surface layers (wet, grime, mould, slime, rust) that go on any object or material in patches, haze in a box, and a bloom over a threshold as the only lens effect. Two unrelated demo recipes (a damp room, a portal in a wall) are plain calls in the demo, not kit settings. Two films were rebuilt from the blocks with every key and cut unchanged. Whole films, every 6th frame at 1280x720 (linux, RTX 5090, EEVEE, card not checked for other jobs): mean luma 0.485 and 0.456 before, 0.437 and 0.448 after; black level (1st percentile of luma) 0.284 and 0.291 before, 0.096 and 0.099 after; mean CIELAB chroma 9.3 and 11.7 before, 14.9 and 15.1 after; colourfulness (Hasler and Süsstrunk) 17.4 and 19.0 before, 49.0 and 47.0 after, level with the pack's earlier films (34.6 to 51.4). Four datablock digests (demo, two opt-in dials, a probe scene) were identical before and after: removing the dial and adding the blocks left the default look alone.
**Rule.** A style is its figures, materials, camera and lens feel, render settings, colour handling and optional content controls. What a scene contains and how it is lit belongs to the scene. A pack offers small, orthogonal blocks for that (lights that belong to objects, surface layers for any material, local atmosphere), each with one short example, and no named setting, no mood preset and no dial that bundles lighting, grade and surfaces. Before a pack is called done, build two or three unrelated settings from the same blocks.
**Where.** The pack's library and README "Building blocks" in the kit; this skill: `references/scope-and-blocks.md` and rules 15 to 18.

### 2026-12-06 · a pack · A brightness band was met by grey mud; the mud came from grading under low light

**What happened.** The dial above had a target, a mean-luma band, and two films met it while measuring half the chroma of the pack's other films: a brightness number says nothing about colour or blacks. After the frame-wide effect was gone, a first rebuild from the blocks still measured chroma 10.9 and 11.5. The rest of the mud was the pack's darkening knob: it darkens and drains every material, and under a lighting balance that is already low the two multiply. With the knob's darkening and draining set to 0 and its tint near neutral (the content it carries stays), a cooler fill and a warmer practical, chroma went to 14.9 and 15.1 at the same mean luma.
**Rule.** Colour never comes from a frame-wide grade, and a dim scene is not made by darkening materials: turn the key/fill balance down and tint with the lights (a warm practical against a cool, low fill gives coloured shadows and clean blacks). A look target is three numbers, not one: mean luma, black level and a chroma or colourfulness measure, compared with the pack's own reference films.
**Where.** The pack's README (rules under "Building blocks"); this skill: `references/controls.md` "Escalation knobs" and `references/pitfalls.md`.

### 2026-12-06 · a pack · Haze belongs to a light; a practical in frame is placed per cut

**What happened.** An EEVEE volume over the whole room under sky fill (densities 0.25 and 0.6 tried) lifted the blacks everywhere: a grey veil, the same fault as the removed effect. The same volume as a box round the bulb gives the halo and leaves the rest of the frame clean. Cost on two films, three workers, 1280x720, 24 samples: 111 and 112 ms a frame wall against 82 and 88 before; the shadowed point light and the volume are the difference, the surface layers are 14 to 20 nodes per material and no objects. The bare bulb then had to move twice in one film: its halo sat on the on-screen document in one cut and directly above a head in another, each seen only in that cut's stills.
**Rule.** Atmosphere is local: a box round the light it belongs to (a lamp, a beam, a glowing object), never a volume over the set. A light source that is visible in frame is placed per cut: project its position into every cut camera before keeping it, and keep it off text and faces.
**Where.** The pack's README; this skill: `references/pitfalls.md`.

### 2026-12-06 · workflow · A second version next to the first needs an output tag in the render script

**What happened.** Two films were re-rendered as a second version while the first had to stay (its sound is cut to frame). The kit's shared production render script always writes `out/<film>/<mode>` and clears that folder's frames, so the old finals were moved away, the render ran, and both folders were renamed back (a wrapper script, with a guard that refuses to run when the parked folder exists). Frame counts and cut frames were then compared between the versions before anything was delivered: 470 and 528 frames, all twelve cuts on the same frames.
**Rule.** A production render script takes an output tag (or folder), so a new version of a delivered film never writes where the delivered frames are. A re-render that only changes the look reports frame count and cut frames against the delivered version before the new files are handed over.
**Where.** Not yet (`tools/render_production.sh` in the kit; logged in the run's work log).
