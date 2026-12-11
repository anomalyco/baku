# Pitfalls, with evidence

Each was hit while building or using a pack in Blender 5.3. Tags as in the base skill: [lab] measured in a kit lab or production, [verified-5.3] probed in stock Blender, [unverified] a heuristic. The base skill's `references/api-5.3-pitfalls.md` has the full API list; these are the ones that matter most for packs.

## Drivers and controls

- **Drivers die when properties are added after the first depsgraph update.** The evaluated copy lacks the late property; drivers reading it are flagged invalid, read 0 and stay dead: lights sat at their pivot inside a head. Create every controller property first, or `update_tag()` + `view_layer.update()` and revalidate (`rig.revalidate_drivers()` must return 0). Minimal repros exist in the kit's lab and character tests. [lab, reproduces in stock 5.3]
- **Python writes to a custom property need `owner.update_tag()`** before `frame_set` or a render, or drivers keep the old value. [lab]
- **Non-simple driver expressions fail silently** under `--factory-startup`; over 255 bytes they are truncated silently. [lab]
- **Driver values near 0 snap.** A driver whose expression was the literal 0.0001 evaluated to 0.0. Use 0.001 as the "hidden" floor. [lab]
- **Keys clamp to the property's UI range** at evaluation; direct assignment does not. A probe that assigns values can pass while the render is wrong. [lab]
- **Headless `keyframe_insert()` writes Bezier**, ignoring the user preference: holds drift between keys. Set interpolation per key in `finish()`. [lab]
- **Blender 5 actions are layered:** `action.fcurves` is gone; walk layers -> strips -> channelbags (`bkit.all_fcurves()`). [verified-5.3]
- **A motion helper keyed twice on one control in one frame** (a pose and a ramp) raised `ZeroDivisionError` in the shared key resolver. Workaround: one key per control per frame. Not yet fixed in the kit when this was written. [lab]

## Visibility and geometry

- **`hide_render`, not `visible_camera`, on collection instances.** EEVEE ignores `visible_camera` on collection-instance empties (it works on plain meshes); the instanced wall still rendered. Key `hide_render` for camera-side walls. [lab, stock Blender]
- **Exact zero scale** trips `scene.validate` (now an info note in blender-agent with the `hide_render` alternative) and a one-axis squash leaves a hairline: hide by 0.001 on every driven axis. [lab]
- **Quick primitives have no UVs:** `bmesh.ops.create_*(calc_uvs=True)` writes none unless the bmesh already has a UV layer (`bm.loops.layers.uv.new()` first). UV textures then sample one texel; belts and flipbooks render flat. Procedural packs avoid this with object- or generated-space coordinates, but those swim on deforming meshes (acrylic eyes lost their irises under a flattening modifier). [verified-5.3]
- **`matrix_world` is stale** after setting location or rotation until `view_layer.update()`; a projection test read a 622 px "radius" before the update. [verified-5.3]
- **Skinned parts must follow the rig object**, not only its bones: a pack fix was needed when figures were moved by their armature object (a topple helper keys the object). [lab]
- **The rig's `sit` moves the body back along its facing;** motion helpers undo it so the hips land on the target. Hands are in body space: key the body first, then the hands. [lab]

## Shaders, light and render

- **Exact-zero shader inputs recompile.** Blender prunes a branch multiplied by an exact 0, so moving the input off 0 later is a new shader: 21–71 s on a heavy group against 1.3 s with 1e-4. [lab]
- **A frame-wide grade turns every colour toward one mud.** A compositor effect for mood (lift, drain, tint, soften, vignette) gave two films a black level of 0.28 and a mean chroma of 9 and 12 where the pack's other films measure 11 to 23; rebuilt from lights with the same keys the black level was 0.10 and the colourfulness 2.5 to 2.8 times higher at the same mean luma. Tint with lights (`scope-and-blocks.md` "Colour"). [lab]
- **A material-darkening dial under a dim lighting balance multiplies into grey.** Dim the balance, not the materials. [lab]
- **A volume over the whole set under ambient fill is a veil:** it lifts every black. A box round the light it belongs to gives the halo and leaves the rest clean. A shadowed point light plus a volume box cost about 30 % per frame in EEVEE (111 and 112 ms wall against 82 and 88 without, three workers, 1280x720). [lab]
- **A light source visible in frame lands on something in one of the cuts:** a bare lamp's halo sat on a screen's text in one cut and right above a head in another. Project its position into every cut camera before keeping it. [lab]
- **A surface layer on a cached material changes everything that shares it.** Packs cache materials by name or colour; layer copies of an object's materials and look materials up on the object afterwards. [lab]
- **A sun's -Z is the direction the light travels.** Aimed the other way, a face sat entirely in the shadow band. [lab]
- **Lighting presets can sit outside your room:** a preset's key light at x = -2.8 behind a wall at -2.7 rendered a head black. Check light positions against the set shell. [lab]
- **Fills with specular** turned a scalp into a glass dome; fills get `specular_factor = 0` and no shadows. Point lights put hot spots in glossy floors. [lab]
- **The Cycles device is the scene's** (`scene.cycles.device`, saved in the file, `CPU` in a fresh scene): without `C.scene.cycles.device = 'GPU'` a GPU session renders Cycles on the CPU about 20x slower, and the render warns. [lab]
- **Contact sheets** used to draw with blender-agent's own fast engine and showed none of a shader-made or Cycles look; since blender-agent ea979f1 they default to the scene's engine. Old pack READMEs may still say otherwise. [lab]
- **Shared-card VRAM pressure** dropped geometry from late frames of a fixed 6-chunk render and once gave silent dark frames; size workers from free VRAM. [lab]

## Time

- **fps assumptions.** Packs ran at 24 fps (on 1s or 3s) and 30 fps (on 1s or 2s). The kit's character package reads fps from the scene (`fps / fps_base`) and scales frame-count parameters (walk/run/jump counts are frames at 24 fps; procedural, face and overlap counts at 30). A helper that hard-codes 24 or 30 is off by 25 % in the other rate. Set `scene.render.fps` in `setup()` before building motion, and convert `f30 = round(f24 x 1.25)`. `fps_base` is a float32 (one of the API surprises in the build analysis): compute fps as `fps / fps_base` and compare with a tolerance. [lab]
- **Stepping and cuts.** On 2s, holds start on odd frames; on 3s, on 1, 4, 7. A cut on an in-between frame shows a half-held pose for one drawing; a render with `frame_step` that does not match the stepping renders duplicates or misses drawings. [lab]
- **Hop and spring settle keys overlap the next action** when actions are closer than the settle (about a quarter second for springs): a figure snapped to the floor mid-air. Space actions or key raw. [lab]

## Placement

- **Typed coordinates drift.** Production builds held 25–246 xyz literal tuples and 180–1,150 float literals each; cameras were retuned 2–5 times after sheets and rooms showed void past their edges. Measure sizes (`dimensions`, `scene.object_inspect` bounds), frame from the measured frame height (16:9 at 50 mm shows about 0.40 x distance vertically; at 56 mm about 0.36 x), and use the kit's `framing`/`shots` and blender-agent's spatial queries when available. [lab]
- **Keep props off the camera-to-face line;** a monitor between camera and a turned head hid the whole face. [lab]
- **Flat props are invisible from a low or orthographic camera;** tilt them toward the camera (a sheet on a 30° slope, an upright card in a hand). [lab]
- **A figure faces -y at turn 0** in the kit rig; know your camera's azimuth and cheat bodies toward the lens, turning only heads toward each other. [lab]
