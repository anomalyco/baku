# Making a film in a pack: the agent workflow

The fast path with Baku (`ba`), the review loop at strip size, and the production template. The `baku` skill is how to drive Baku; `ba describe <cmd>` prints a command's signature and an example (`--full` the full contract). SKILL.md "Baku fast path" lists the commands this page uses.

## Where agent time went (why this workflow)

From 15 sessions, 40 wall hours, 1,655 tool calls:

- 56 % of active time was the model generating; 24 % of calls were **reading** kit source and docs, re-reading after context compactions.
- 19 % of active time was tool calls that only **slept or polled** for a render (198 calls); `job.wait` was used 0 times.
- 136 calls went to **full rebuild and re-render for a small change** (one key, one camera).
- ~30 embedded-Python probes asked for world transforms, bounds and driver values at a frame, which `scene.object_inspect {name, frame}` returns; 0 uses of `snapshot.*`.
- 13 incidents of **reinvented helpers** (tile, sheet, sequence, luma scripts) standing in for `render.contact_sheet`, `render.sequence` and `job.wait`.
- Builds themselves took 0.3–3 s. The cost is authoring and render turnaround, not build execution.

## The fast path

1. **Read the pack's README and demo, not the library.** Copy the demo `build.py` (or an earlier production) as the template.
2. **Plan as data** before code: a cut list (shot name, first frame, camera, size, what it is for), the beats with frames, and for each shot the one thing that must read at strip size.
3. **Build in Blender, then open the result once:** `blender -b --factory-startup -P build.py -- --save /abs/film.blend` (as the pack's `render.sh` does), read the build's own output (object and driver counts, `non_simple`, `invalid`), then `ba --session <film> session.open --path /abs/film.blend` and `scene.validate`. From here every change is a Baku script on the open scene, saved with `session.save`.
4. **Inspect, don't probe.** `scene.object_inspect {name, frame}` for transforms, bounds, driver values; a read-only script returns any one value. Measure figure and prop sizes before placing cameras: one pack's figure heads were about 1.9 m and every first camera sat inside them. Then check framing and placement without rendering: `scene.inspect` (`shots`: one per cut, right camera and frames), `camera.project --camera <cam> --objects '["<head mesh>"]' --frame_start <first> --frame_end <last> --exact` per shot (`in_frame`, `cropped`, `frame_coverage`), and `scene.overlaps --against '["<prop>"]' --exact` for props.
5. **Snapshot before risky edits** (`snapshot.save`, `snapshot.diff`, `snapshot.restore`): milliseconds, no GPU.
6. **Review per shot at strip size** (Baku queues each render for a GPU slot itself; no gate script): `render.contact_sheet --shots --path /abs/shots.png` for one tile per shot from the markers (`--per_shot 3` for a row each; cached per shot, so re-runs render only changed shots), or explicit `frames` per beat (it renders with the scene's own engine and look by default, so packs built in shaders or Cycles show as they will render); `render.sequence` at 640x360 and review samples for timing.
7. **Long renders as jobs:** `ba --session <film> render.sequence --json '{"out_dir": "/abs/frames", "background": true}'` returns a `job_id`; `ba --session <film> job.wait --job_id job-000001 --timeout_ms <just above expected>` blocks on it; on `timed_out`, wait again. A job holds its session: do other scene work in another named session meanwhile. Never `sleep` loops or detached `nohup` polling.
8. **Re-render only what changed:** the shot's frame range (`frame_start`/`frame_end`), not the film. Keep the warm GPU session for the production.
9. **Write back** approved values to `build.py` and the keys; rebuild from scratch before the final.
10. **Stop every session you started, by name** (`ba --session <name> session.shutdown`), never `ba daemon stop --all` on a shared machine.

**Cycles packs:** a render runs on the scene's `cycles.device`; Baku never sets it, and a fresh scene says `'CPU'`. Set `scene.cycles.device = 'GPU'` in `setup()`, next to the engine (it is saved in the `.blend`); for a single render on the GPU, pass `device: 'GPU'` to `render.frame`, `render.contact_sheet` or `render.sequence`; otherwise the same file renders on the CPU about twenty times slower (the render's `warnings` say so). The render result's `device` says which ran (`OPTIX`, `CUDA`, `METAL` or `CPU`).

**Frame stats are hints.** Per-frame brightness and blank flags are for frames that are not meant to be dark; cuts, blackouts and flashes are intentional. Look at a flagged frame; never stop or retry a render on a flag alone.

## The review loop at strip size

- **Strip first:** one tile every 0.5–1 s of film, tiles about 240–480 px wide. Read it as a stranger: does setup -> turn -> payoff read without dialogue? Fix what doesn't before any final.
- **One question per sheet:** framing, light, key poses, a text's legibility. Label tiles by shot.
- **Hero stills** of the shots that carry the story at full size, only after the strip reads.
- **Measure what you can:** mean luma per shot, the black level and a chroma measure next to the pack's reference films (a brightness band alone was met by a grey picture), text cap height in pixels, subject inside frame on first and last frame of every move.
- **Ask what a stranger misses.** Story agents' honest "doesn't read" lists were the most useful review output: small text in wides, a prop airborne off-screen too long, a detail visible only in close shots, a colour that grades to mud under the variant.
- Typical cost per 15–19 s film: 3–4 review passes at 640x360, 5–10 contact sheets, about 20 single frames, one final.

## Production template

```
productions/<film>/                 local, git-ignored
  build.py        imports the pack and lib by path; module purge for re-runs; reset(); setup; set; light; camera;
                  figures; keys; Take.bake(); finish(); cut list -> camera markers; audits; --save; result = main()
  <app>.py        in-world screens and signs for this film, built from the pack's UI primitives
  README.md       premise, style and knob values, length and shots, files, measured costs, rebuild commands
  timing.json     see below
  sound.md        see below
  preview.mp4  master.mp4  hero.png  strip.jpg
```

**Cut list.** One table, also the source of the camera markers: `| Shot | First frame | Camera | Size | Purpose |`. Frames are 1-based; time = (frame - 1) / fps. Keep cuts on held drawings (odd frames on 2s; 1, 4, 7 on 3s).

**`timing.json`** (fill every field; a sequence helper once left width, height and samples null):

```json
{"frames": 557, "fps": 30, "style": "<pack>", "engine": "BLENDER_EEVEE",
 "width": 1280, "height": 720, "samples": 32, "ms_per_frame": 138.6, "wall_s": 77.8,
 "build_s": 1.6, "objects": 591, "drivers": 1137, "card": "idle",
 "review_pass": {"width": 640, "height": 360, "samples": 12, "ms_per_frame": 56.9, "wall_s": 32.6},
 "hero": {"frame": 505, "width": 1920, "height": 1080, "samples": 64, "render_ms": 298}}
```

**`sound.md`** (cue sheet for whoever generates and mixes the sound):

```markdown
# <film>: sound
- **Picture:** <fps> fps, <N> frames (<s> s). Frame 1 is t = 0; time = (frame - 1) / <fps>.
- **Shots (first frames):** 1 wide, 50 ..., 100 ...
- **Character of the mix:** one or two lines (world, materials, register, no dialogue).

## Ambience
One line of room tone, loopable.

## Cues
Durations are the sound's length, not the action's. Loudness is relative to the other cues.
| Frame | Dur (s) | Sound (sound-effect prompt) | Loud |
|---|---|---|---|
| 13, 25, 37 | 0.25 each | <what it is, material, size, distance, mood: one single sound> | mid |

## Voices (non-verbal)
| Frame | Who | Sound |
```

Rules: one sound per cue (a short, specific prompt per event, not a sequence); repeated events list their frames on one row; frames must match the final build, so freeze frames before the sound is generated and never shift them afterwards (pack changes that would move frames are opt-in for exactly this reason). Generated takes often open with a quiet breath or noise: a mixer that trimmed lead-ins at a fixed -50 dB placed them 3–18 frames late or cut them off. The proposed fix, trimming each take where it first reaches about -20 dB of its own peak, was measured per take but not yet applied [unverified].
