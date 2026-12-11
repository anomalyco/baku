# Controls, escalation knobs, text and UI

## Control design

- **One controller per thing that acts.** `CTRL_<figure>` (or the figure's `ctrl`), `CTRL_light`, `CTRL_cam_<name>`, `CTRL_<prop>`, `CTRL_<look>`. Each property has a default, a range and a description (`id_properties_ui(...).update(min=, max=, description=)`); the description shows as a tooltip and in `scene.object_inspect`. Why: an agent can list every knob of a scene in one call and key it without reading code.
- **Below the controller, only drivers.** Empties, constraints, modifier inputs, shape keys, material Value nodes, light energies. Nothing below is keyed directly except baked FX (drops, flying sheets) and, if the pack says so, cameras.
- **Simple expressions only, short.** Arithmetic, comparisons, ternaries and the whitelisted functions (`sin cos ... min max clamp lerp smoothstep frame`), under 255 bytes. Why: `--factory-startup` and freshly opened files run without Python auto-exec; anything else fails silently, and longer expressions are truncated silently. Audit after every build: `bkit.audit_drivers()` (non-simple 0) and `rig.revalidate_drivers()` (0 invalid). [lab]
- **Add properties before the first depsgraph update** (create the controller and all its properties, then build what reads them), or call `ctrl.update_tag()` and `view_layer.update()` after adding late ones and revalidate. A Python write to a property also needs `update_tag()` before `frame_set` or a render. Why: the evaluated copy misses late properties; drivers read 0 and stay dead. Reproduced in stock 5.3. [lab]
- **Animated values clamp to the UI range.** F-curve evaluation writes through RNA, which clamps to the property's min/max; a direct Python assignment does not, so a probe can look right while the render is wrong (a head nod keyed to -94 stopped at the -40 limit; a turn keyed past 180 clamped silently). Widen the range before keying past it and verify through `frame_set`, not by assignment. [lab]
- **Hide by scale with a floor of 0.001 on every driven axis**, or key `hide_render`. Why: exact 0 trips `scene.validate`; a driver literal of 0.0001 evaluated to 0.0; squashing one axis leaves a visible hairline. [lab]
- **Time-free motion is a driver on `frame`** (breath, boil, tremble). Anything with memory is baked keys.
- **Stepping lives in `finish()`.** It adds the STEPPED modifier (step N, holds starting on frame 1 of each step), sets `frame_step`, and sets interpolation on every key. Call it last, and before anything samples the animation (camera placement through `frame_set`).

## Opt-in knobs, identity defaults

Every control added after a pack has been used by a production is opt-in:

- The default value reproduces the old look exactly. A function knob (`dial(0)`) returns early; a figure option (`build(..., extras=False)`) builds nothing new; a material option keeps the same node graph.
- **Prove it on pixels.** Build the demo on the old commit and the new one, render the same 4–8 frames at review size in the same render path, and compare decoded pixels (`ffmpeg -lavfi psnr` reports `inf` for identical frames). File hashes of PNGs are not enough: they differed only in metadata in one check. Cross-process renders also never hash-match, because EEVEE's noise depends on the previous frame rendered; compare inside one path. [lab]
- Why it matters: films get sound cut to frame. Pack changes landed mid-production (a family of look variants, a figure fix, a text change) and no delivered frame moved.

## Escalation knobs: a family of variants without a fork

When someone asks for "the same style, but darker / dirtier / more stylised", add one dial per axis and a small set of pieces, not a second pack. A dial scales one axis of content or material; a place, its lighting set-up and its dirt are not an axis and are built from blocks (`scope-and-blocks.md`).

**Shape of the dial** (from a darkening knob that carried a three-step descent):

- `knob(amount, tint=..., dark=None, desat=None)`, amount 0..1, 0 = the existing look. Secondary parameters default to fractions of `amount` (`dark = 0.5 x amount`, `desat = 0.45 x amount`) so one number is enough and the rest is a refinement.
- **Called once, first, before anything is built.** It sets module state; every material constructor applies `graded(colour)` at creation, so no material is graded twice and nothing is walked afterwards. Document "call it first": materials made earlier are not graded.
- **Light defaults follow the dial.** The light helper starts sun and fill at `base x (1 - k x amount)` and tints them; strengths stay on `CTRL_light` so a production can key them.
- **The grade and a low lighting balance multiply.** When a scene dims the lights itself, turn the dial's secondary parameters (`dark`, `desat`) down or to 0 and keep its tint near neutral; what the dial carries besides the grade stays. Two films went from a mean chroma of 10.9 and 11.5 to 14.9 and 15.1 with this, a cooler fill and a warmer practical, at the same mean luma. [measured 2026-12-06]
- **What is exempt from the grade is the point.** Emissive materials (screens, lamps, signs) and the story's accent materials are never graded, so what the story needs stays readable while the room descends.
- **Readability is restored with practical lights**, not by undoing the grade: `glow(name, loc, colour, power, spot=...)` returns a controller with `power`, and lights the place where the action is.
- **New pieces are separate opt-in builders** (a material family, decals, a figure option with extra controls, new `Take` verbs), each documented with its cost: a figure with the option was 97 objects and 197 drivers against 26 and 89 without, building in 0.14 s against 0.05 s, at the same per-frame cost. [measured 2026-12-06, idle card]
- **Give each step a measurable target.** The three steps were defined as mean-luma bands (0.52–0.62, 0.30–0.42, 0.10–0.22) and measured on the preview (0.60, 0.40, 0.20, against 0.81 for step 0). A band turns "darker" into a check. A brightness band alone is not a look target: a grey, veiled picture met it. Measure the black level (1st percentile of luma) and a chroma or colourfulness measure with it, next to the pack's reference films.
- **Lessons from using it:** colour contrast disappears under coloured light, so key the action with a pale light; glossy "wet" materials glowed and made the darkest step's brightest frame the one full of them (fixed with a darker colour); point lights put a hot highlight in glossy floors (`specular_factor = 0` on that light).

## Text and UI in the world

Screens and signs in a scene are built in the pack's look from primitives under a screen-plane empty: `ui_rect`, `ui_text`, `ui_lines` (bars standing for text), `ui_frame`, `ui_group`, `ui_cursor`, plus a show/hide helper driven from a controller. Layout for a specific app belongs to the production.

- **Count pixels at delivery and at strip size.** A letter needs about 7 px of cap height to read at all; below that, use `ui_lines`. In a wide shot, text is decoration; give anything the story needs an insert. Story agents' most common "doesn't read" item was small display text in wides.
- **Glyph collisions.** Measured on a one-bit pack's built-in font, bold, at every third of a pixel of offset (fewest differing pixels between the two characters at the worst offsets; a character against itself differs by 6–16):

  | Cap height | I / 1 font | I / 1 drawn | O / 0 | S / 5 font | S / 5 drawn | B / 8 |
  |---|---|---|---|---|---|---|
  | 6 px | 0 | 3 | 12 | 1 | 1 | 2 |
  | 7 px | 0 | 5 | 19 | 3 | 3 | 4 |
  | 8–9 px | 0 | 8 | 25 | 4 | 6 | 4 |
  | 9–10 px | 0 | 14 | 34 | 6 | 7 | 5 |

  The built-in font draws 1, I and l as the same stroke: "1 CHANGE" read "I CHANGE", "1 KB" read "I KB". 0/O did not collide (narrow 0, round O); a slashed zero filled its counter below 10 px. 5/S and 8/B stayed close at every film size. [lab, one font; re-measure for another font]
- **Draw ambiguous glyphs as geometry in the pack**, not per production: a 1 with a flag and a foot, generated from the stroke width, same baseline, cap height and alignment as the font. Only texts containing the glyph change (they become one mesh, laid out at build time, no editable body); texts without it stay the same font object, which keeps the demo pixel-identical. Offer the others (`glyph_5`) off by default when they help only from 8 px up.
- **Meaningful 5, 8, S, B at 10 px of cap height or more**, or let context decide ("$58" reads as a number).
- **Hand-held text** (notes, cards) follows the hand's location only, not its rotation, so it stays upright and readable; aim it per shot.
- **UI layers need real separation.** Layers about 0.6 mm apart worked on a 0.5 m screen; a drop shadow less than one layer above the canvas disappeared behind it.
- **Emissive UI is not a light source** in EEVEE or for noise in Cycles: make UI camera- and reflection-visible only, and give the screen a lamp whose colour is the glow.
- **Haze between lens and a screen washes it out:** thin the haze on screen inserts, key it constant on the cuts.
