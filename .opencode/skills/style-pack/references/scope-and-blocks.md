# Scope and blocks: what a style is, and what a scene is built from

What belongs in a pack and what belongs to a scene, the building blocks a pack offers for scenes, how colour is handled, the reuse test, and what makes a pack usable by the next agent without reading its library. Paths are relative to the kit root. The case behind this page is in `lessons.md` (2026-12-06, "A look dial that bundled light, grade and surfaces").

## Style or scene

| The style (the pack) | The scene (a production, or a recipe in the demo) |
|---|---|
| Figure construction: proportions, parts, rig, face | Where it is and what is in it |
| Materials: how surfaces are shaded, the palette, how a colour is made | The state of the place: wet, dirty, overgrown, rusty, glowing |
| Camera and lens feel: projection, focal range, depth of field, what the camera may do | Which lights there are, where, what colour, how bright; the key/fill balance |
| Render settings: engine, samples, view transform, stepping, fps | Where there is haze, dust or steam |
| Colour handling: what is graded and what never is, how a tint enters the picture | Time of day, weather, mood |
| Optional content controls: an axis the style can show more or less of, one dial each, 0 by default | |

The test for any new piece: **could a film in this style take place somewhere this choice would be wrong?** Then it is the scene's, and the pack offers the block it is built from, not the choice itself.

Why: a pack was given one dial for "dirty, damp, airless" that turned on a frame-wide effect, greyed the materials and assumed one kind of room. It was sent back in review: the same style must hold a wet cellar, a pool in an office and a glowing hole in a wall. The rework took a full run and two re-rendered films; rebuilt from blocks with the same keys, they measured the same brightness, a third of the black level and 2.5 to 2.8 times the colourfulness.

## The three block families

| Family | What a block does | The scene decides |
|---|---|---|
| **Lights that belong to objects**, and one balance | Makes an object the source of a light that moves with it (a lamp, a screen, an opening, anything that glows), with a `power` control; one call sets the key/fill balance of the base light | Which objects light the scene, their colour and power, how far the base light is turned down |
| **Surface layers** | Puts one kind of surface change (wetness, a film of dirt, growth, corrosion) on any object, list of objects or material, in patches, by an amount that can follow a control | What gets which layer, how much, in which colour |
| **Local atmosphere** | Haze, dust or a lit beam in a box or a cone, with a density control | Where the air is visible, and round which light |

One lens effect may stay in the pack if it leaves the rest of the picture alone (bloom above a brightness threshold). Anything that moves every pixel (lift, drain, tint, soften, vignette) is a grade and does not belong.

## Rules for a block

- **One job, orthogonal.** A block changes one thing and composes with the others in any order. Why: a block that also dims the lights or tints the frame cannot be used in a bright scene.
- **Generic target and generic name.** It takes any object or material and is named for what it does, never for a place or a mood. Why: a name like a room type gets a parameter for that room next.
- **A controller.** Each block returns a `CTRL_*` with named properties (power, amount, density), so the scene can key it: a layer creeps, a light flickers, haze clears for one shot.
- **The base colour stays** unless colour is the block's job. A surface layer changes roughness, relief and colour inside its patches and leaves the rest of the surface as it was. Why: a block that greys the albedo is a grade.
- **Layer an object, not everything that shares its material.** Packs cache materials by name or colour; a layer on an object works on copies of that object's materials. Document how the copies are named, so later code looks a material up on the object.
- **Identity when unused.** A scene that calls no block has the same datablock digest as before the block existed (`tools/build_digest.py`).
- **Safe to rebuild in a live session.** A block refuses a taken name (or the build clears the scene first), and whatever it attaches outside its objects (World settings, compositor nodes, scene drivers) is removed by the pack's `setup()`. Test "B built after A in one session equals a fresh B".
- **One short example each,** in a README table (block, control, what it does, one line of code), and the same signature and first sentence in the generated starter card.
- **A measured cost each:** nodes, objects, lights, and the per-frame cost of the expensive ones (a shadowed point light, a volume).

## Colour

- **Never a frame-wide grade.** A filter over the frame turns every colour toward one mud and lifts or crushes the blacks of everything, screens and faces included.
- **Tint comes from the scene's lights.** A warm practical against a cool, low fill gives coloured shadows and clean blacks.
- **A dim scene is the balance turned down plus lights with a motive,** not darker or greyer materials. A material-darkening dial and a low balance multiply: when the scene dims the lights itself, turn the dial's darkening and draining down and keep what the dial is for.
- **Measure three numbers, not one:** mean luma, black level (1st percentile of luma) and a chroma or colourfulness measure (mean CIELAB chroma; Hasler and Süsstrunk's colourfulness), on stills first and on the whole film at the end, next to the pack's own reference films. A brightness band alone was met by a grey picture.
- **Atmosphere is local.** A volume over the whole set under ambient fill is a veil; a box round the light it belongs to gives the halo and leaves the blacks.
- **Emissive UI and accent materials stay out of every grade and every layer.**

## Recipes are examples, not API

A place built from the blocks may be shown as a recipe: plain calls in the demo behind a flag (`build.py -- --recipe <name>`) and the same lines in the README, with measured numbers. It is never a function, a constant table or a named preset in the library. Why: a preset is copied instead of understood, and the next place gets a preset too.

## The reuse test

Before a pack, or a new block family, is called done, build **two or three unrelated settings from the same blocks**: for example one dim and dirty, one bright and wet, one lit by a single strongly coloured source. Then:

- No block needed a parameter that only one setting uses.
- The default scene's digest is unchanged, and each setting built after another in one session equals a fresh build.
- Each setting has its three colour numbers in the README, and the dim one keeps the chroma of the bright one.
- Other packs still build (`python3 -I tools/tests/test_build_digest.py`, `python3 -I tools/tests/test_new_production.py`).

## Defining a pack for reuse

| Piece | What it is | Check |
|---|---|---|
| **Generated starter card** | `styles/<style>/STARTER.md`, written by `tools/style_starter.py` from the code: first commands, build calls in order, control tables, the blocks' signatures. Only `styles/<style>/starter_traps.md` is written by hand | `python3 -I tools/style_starter.py --check` fails when a card is stale |
| **Generated API index** | `KIT_INDEX.md` from `tools/kit_index.py` | `python3 -I tools/kit_index.py --check` |
| **Production template on the pack's own setup** | `python3 -I tools/new_production.py <name> --style <style>` writes `build.py`, `shots.py`, `README.md`, `sound.md` and `render.md` using this pack's setup, camera and block calls, not another pack's route | `tools/tests/test_new_production.py` generates and builds the template for every pack |
| **Framing and readability rules as data** | the cut list in `shots.py` (`CUTS`: name, frames, subjects, size) and a `FRAMING` override merged over the kit's rules (`lib/scenekit/readability.py`) | `tools/check_framing.py` on the built scene, no render |
| **One production render path** | `styles/<style>/render.sh --production <name> preview|final`, which calls `tools/render_production.sh` with the pack's defaults | the template test parses every pack's `render.sh` with `--dry-run` |
| **Digests** | `python3 -I tools/build_digest.py [--json OUT.json] styles/<style>/build.py [flags]` on the demo, the demo with each opt-in control, and a probe scene for pieces the demo lacks | equal before and after: the default is unchanged |
| **Rebuild order** | "B built after A in one session equals a fresh B" | a bpy test in the pack's `tests/` |

Why generated: a page written by hand is stale after the next code change (a template line kept naming a result field that had been renamed), and agents read the card, not the library. Why a template per pack: a template that shows another pack's camera or session set-up is copied as it stands.

**A digest records a change; it does not forbid one.** When the default look is meant to improve, take the digests with `--json` on both sides, say in the README and the commit which datablocks moved and why, and re-measure the cost table. What must not happen is a default that moves without anyone having decided it, or another pack's digest moving at all.

## What not to do

| Don't | Why | Do |
|---|---|---|
| A look dial that bundles lighting, a grade and surface dirt | One number then stands for one kind of place; it cannot be half used, and its parts cannot be keyed apart | Separate blocks; a dial only for one axis of content |
| A frame-wide filter for mood or tint | Every colour moves toward one mud; blacks lift; screens and faces go with the rest | Lights with a motive and the balance |
| Named setting or mood presets in the library | Each new place needs a new preset; agents copy presets instead of composing | Recipes as plain calls in the demo and README |
| Darker or greyer materials to make a dim scene | Under a low balance the two multiply into grey | Turn the balance down, keep the materials |
| A volume over the whole set | A veil that lifts every black | A box round the light it belongs to |
| A brightness band as the only look target | Met by a picture with half the chroma | Mean luma, black level and chroma against reference films |
