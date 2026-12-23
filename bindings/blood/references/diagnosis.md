# Diagnose what changed on screen

Start with one bad frame, the frame before it and one isolated control. Record camera, seed, device and resolution. Change one parameter. Reopen every result at display size and inspect the critical crop at 100%.

| Symptom | First discriminating check |
|---|---|
| Cheap or toy-like | Compare feature sizes to a boot or hand. Check thickness, bores, fasteners, load path and contact shadows. Look for one repeated bevel size. |
| Faceted | Inspect the silhouette. Increase segments for a broken outline; use `.smooth(60.0)?` for a broken highlight. Keep real creases. |
| Plastic | Move a broad reflection. Check albedo versus data color spaces, normal strength, roughness breakup, metal exposure and coat. Remove liquid material overrides. |
| Flat | Switch off fill and ambient. Put the rim behind the moving edge. Check for a visible light panel or a horizon tangent. |
| Empty, black or magenta | Read the first native error. Check asset paths relative to the launch directory, active cut, aim, UVs and worker device. Disable one map at a time. |
| Floating or passing through | Measure signed bounds at the frame. Inspect a side view. For a jet, verify explicit collider registration, grid pitch and emitter clearance. |
| Rain reads as wire | Check `material: .None`. Compare streaks on/off, then shorten shutter, reduce width, or darken the background. Use a separate receiver. |
| Missing or corrupt sheet | Check available space and quota under `TMPDIR`. Render one still with the same device and frame before retrying. |

```sh
bb=bindings/blood/scripts/baku-blood
"$bb" run my_film --still contact.png --at f8 --samples 64
"$bb" run my_film --sheet check.png --frames 3,7,8,11,15,20 --columns 3 --size 640x360 --samples 32
```

`s.frame(8)?` selects the sample for clearance and `s.lint()?`. Lint validates scene export, not lighting. After `s.render(film,"contact.png",8)?`, `baku.is_blank("contact.png")?` checks luminance and variance. A nonblank result can still be wrong. Inspect the still and every tile. For determinism, compare `11,3,11`. Raise samples only once timing, framing and material response are right.
