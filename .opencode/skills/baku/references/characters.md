# Characters: stage a performance

**NEVER build humans out of spheres or boxes.** Use a dressed, skinned asset. The Blood integration accepts staged files; no extension runtime is needed at render time.

1. In a Baku authoring session, use `baku.humanoid` 0.9 with an installed preset. Fit face, skin, hair, garments and footwear on the same body. Use the extension's hand solver for grip, side and prop radius. Stage visible meshes, active UVs, materials, bind weights and the armature in a local blend. Bake non-armature modifiers and procedural hair to mesh before staging. Keep the prop separate.
2. `s.import_blend(path)?` appends visible meshes; `s.import_glb(path)?` accepts embedded binary glTF triangles with TEXCOORD_0 and skins, converting Y up to Z up. Each returns an `Asset` with `.at`, `.rot`, `.scale`, `.part(original_name)`. Imported cameras and lights do not replace the shot.
3. `s.humanoid(path)?` requires a bound skin. Use actual names from the rig. Local bone angles are radians. A static pose overrides that joint's motion. Native blend actions sample at the film frame; `.motion(path,start)?` reads matching-name BMOT rotations and root displacement relative to the first sample. Match clip and film fps; one clip sample advances per frame. Retarget other skeletons before import.

```blood
let actor = s.humanoid("crew.blend")?.at(-0.75,0.35,0.0)?.rot(0.0,0.0,0.5)?
actor.motion("reach.bmot",8)?.pose("head",0.08,0.0,-0.12)?
let boot = actor.asset.part("Boot.L")?
s.frame(12)?
let gap = baku.clearance(boot,deck)?
```

Check approach, load-bearing contact and release from two views. Verify heels and toes separately, then thumb opposition, finger pads, wrist angle, cuff and hem intersections. A whole-body bounding box cannot tell you if fingertips touch a handle. Use a close crop; fix the pose or re-fit the garment in the source.
