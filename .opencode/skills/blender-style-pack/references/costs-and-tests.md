# Costs and tests

## What to measure

| Number | How | Why |
|---|---|---|
| Build seconds, objects, drivers | time `build.py` (or `python.run_file`'s timing); count `bpy.data.objects` and drivers in the build's result | Builds were 0.2–8 s; a build that grows past a few seconds is usually per-piece objects (one object per drop) |
| First frame vs steady ms/frame | `render.sequence` result: `chunks[].first_frame_ms` and the per-frame stats; or `bkit.RenderLog` -> `timing.json` | The first frame in a process is shader compile: 106 ms against 11 ms steady (one-bit pack), 726 against 438 (path-traced), 6.5–8 s against 0.5–1 s cold (EEVEE demos), 41–181 s after a material change on a 55-material pack |
| ms/frame per size and samples | at least review size (640x360, low samples) and final (1280x720 or 1080p) | Path-traced cost grew nearly linearly with pixels (156 ms at 640x360 -> 449 ms at 1280x720, same scene) |
| A long scene, not just the demo | the first real production | Demos underestimate: one pack's demo was 100 ms/frame at 24 samples, its first 557-frame scene 139 ms at 32 samples |
| One still at hero size | `render.frame` | Heroes and posters: 0.3–1.3 s |
| GPU minutes per production | sum of review passes, sheets, finals, heroes | 1–8 min per 15–19 s film across packs; the budget a coordinator plans with |
| Card shared or idle | `gpu_slot.free_vram_mib` and `gpu_wait_ms` of the renders; say it next to every number | Shared-card numbers were about twice the idle ones |

Write every number with its date, machine, engine and render path.

## The README cost table

```markdown
## Measured (<GPU>, <engine> through blender-agent, <workers>, card idle|shared, YYYY-MM-DD)

| What | Size | Samples | Cost |
|---|---|---|---|
| Demo build (N objects, M drivers) | | | 0.4 s |
| Demo, F frames | 1280x720 | 32 | 448 ms/frame (438 steady, first 726), 54 s in all |
| Review pass | 640x360 | 12 | 57 ms/frame |
| A long scene (N objects, M drivers, two figures) | 1280x720 | 24 | 449 ms/frame, 189 s |
| One still | 1920x1080 | 64 | 1.3 s |
| Encode | | | ~1 s |
```

Add a sentence on what you pay for ("three to four times the EEVEE packs, for light through haze") and a rule for what not to tune ("the sample count is fixed; if a frame is noisy, lower the haze or add light").

## Where the cost is and what to do

- **Compile, not frame, dominates small changes.** Material cost in EEVEE is compile time. Batch material changes; a recolour is a cache hit, but an input that crosses **exactly 0** is a new shader (21–71 s on a heavy group, against 1.3 s with 1e-4). Default and key animatable inputs to 1e-4, never 0, when they may move. [lab]
- **Keep caches warm.** Blender's Vulkan pipeline and SPIR-V caches and NVIDIA's shader disk cache live in blender-agent's shared shader cache (`~/.blender-agent/shader-cache`, bounded by `config.shader_cache_size`). NVIDIA's own default is 1 GB shared with every other program and filled on a shared box, making every chunk recompile for 30–48 s. If frame 1 of a warm run takes more than ~5 s, suspect a cache bound that is too small. [lab]
- **Render only distinct drawings.** On 2s or 3s with a static or stepped camera, render with `frame_step` = the stepping and hold each image in the encode. Prove it once: in an every-frame render, 105 of 105 even frames were pixel-identical to the odd frame before them.
- **Workers help long ranges.** `render.sequence {"workers": 2}` on finals; one worker for short ranges, where pool start-up and the scene copy likely cost more than they save [unverified]. Size workers from free VRAM on a shared card (one heavy chunk peaked at 2.7 GB; a fixed 6 chunks dropped geometry next to other jobs).
- **Opening a file can cost more than rendering it** in a cheap pack (one-bit: 150 drawings in 1.9 s). Keep one warm session per production rather than one per render.
- **Fixed sample counts.** No sample searches, no simulation seed hunts: a rigid-body collapse search before any pack existed left 555 parameter and log files and took 11 min 44 s of Cycles for 7.5 s of film; every pack renders the same length in under 1.5 min.

## Tests

| Test | What it checks | How to run |
|---|---|---|
| **Demo regression** | default look unchanged after any pack or shared change | build old and new demo, render the same 4–8 frames in one path, compare decoded pixels (PSNR inf) |
| **Digest** | opt-in controls and unused blocks leave the default scene unchanged; when the default is meant to move, which datablocks moved | `python3 -I tools/build_digest.py [--json OUT.json] styles/<style>/build.py [flags]` before and after, on the demo, the demo with each opt-in control, and a probe scene for pieces the demo lacks |
| **Rebuild order** | B built after A in one live session equals a fresh B: nothing outlives `setup()` (World settings, compositor nodes, scene drivers, taken controller names) | a bpy test that builds both orders in one process |
| **Reuse** | two or three unrelated settings build from the same blocks and validate (`scope-and-blocks.md` "The reuse test") | demo flags; one still each, with mean luma, black level and chroma |
| **Template and generated pages** | the production template builds for every pack on its own setup; starter cards and the index are fresh | `python3 -I tools/tests/test_new_production.py`, `python3 -I tools/style_starter.py --check`, `python3 -I tools/kit_index.py --check` |
| **Demo health** | `non_simple 0`, `invalid 0`, `scene.validate` 0 errors, expected object and driver counts | in `build.py`'s result; blender-agent's build health summary when it lands |
| **Unit tests** (plain `python3`) | pure helpers: curves, springs, ballistic bakes, glyph layout, palette grading identity at 0, fps scaling | `python3 -m pytest styles/<style>/tests`; shared: `lib/character/tests/test_*.py` |
| **bpy tests** | skin builds by name with valid drivers; every face or look control moves something and at its default leaves every driven transform where it was; adapter registered under the right name | `blender -b --factory-startup --python-exit-code 1 --python styles/<style>/tests/test_*_bpy.py`, or `ba python.run_file` in a CPU session |
| **Knob tests** | knob at 0 returns the original colours and builds no extra objects; knob at 1 builds and validates | unit test for the grade function, bpy test for the build |
| **Extremes** | the tallest, widest and most extreme pose inside set and frame | one still per extreme before the first film |

Write regression tests for bugs production agents hit (two keys on one control in one frame dividing by zero; settle keys of one hop landing inside the next; a control clamping silently). Each was worked around in a production and reported, not fixed: put the test in the pack so the next production does not hit it.

**Before pushing shared code** (`lib/`, `tools/`): rebuild and preview every pack's demo, run every `tests/` folder, and grep `lib/` for style names.
