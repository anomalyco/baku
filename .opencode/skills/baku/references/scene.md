# Scene: libraries, assets and cameras

## Assets, libraries and collections

```blood
let prop = s.import_asset("props/crate.fbx")?
let body = prop.part("Body")?
let hero = s.humanoid("rigged/hero.glb")?.at(0.0, 0.2, 0.0)?
let linked = s.link_asset("master.blend", "Set_Dressing", true)?
```

- `s.import_blend(path)?`, `s.import_glb(path)?` and `s.import_asset(path)?` (auto-detects `.blend`, `.glb`/`.gltf`, `.fbx`, `.obj`, `.stl`, `.ply`, `.usd`/`.usda`, `.bvh`) return an `Asset`; `asset.part("Name")?` returns an `Obj` usable with materials, clearance, decals and `FluidCollider.mesh(body, true)`. `s.humanoid(path)?` loads a rigged character (`Humanoid.at/rot/pose/motion`).
- `s.export_asset(frame, path)?` and `s.export_asset_ex(path, baku.ExportOptions { ... })?` write by extension; `ExportOptions` carries `selected_only`, `draco`, `VertexColorMode` and `AnimationMode` (`.Actions`, `.NlaTracks`, `.ActiveActions`, `.Scene`).
- `s.link_asset(blend_path, name, make_override)?` links a named object or collection from another `.blend` library and returns `Vec<Obj>`; `make_override: true` creates editable overrides immediately. Loading the open `.blend` into itself is refused.
- Edits to linked data without an override are lost on reopen. Use `s.save_blend_current(path)?` for the live engine, or `s.save_blend_ex(path, baku.SaveBlendOptions { ... })?` to control packing and error reporting.
- `s.collections()`, `s.collection(name)`, `s.find_collection(name)`, `c.objects()` and `c.all_objects()` traverse the scene hierarchy.

## Match a target image's camera

1. **Fit from targets:** `let cam = s.camera_fit(targets, film, azimuth, elevation, fill, lens)?` frames a set of objects from a spherical direction and returns the fitted `Camera`. `s.camera_ex(baku.CameraEx { ... })?` keys an explicit pose; `cam.project(film, xyz)?` and `cam.unproject(film, xyd)?` convert between world points and render pixels (no mirror tracing).
2. **Judge by the render:** render the frame, then compare against the reference with `baku.image_diff(reference, render, heatmap)?`, `baku.image_stats(path)?` and `baku.visual_diff(...)?` ([Read the metrics](diagnosis.md)). Move content right/down and check the diff bbox before changing the lens.
3. **Spatial checks without a render:** `s.overlaps([a, b])?`, `baku.clearance_exact(a, b)?` / `s.clearance(a, b)` and `obj.section(origin, normal)?` measure contacts, coverage and slices on the real mesh.
4. **Separate light from local changes:** compare `image_stats(...).mean_luma`, `clipped_pct` and `std_luma` before chasing a residual with more lighting edits. Render the same frame with `s.render_aovs(film, frame, "ao", "ao.png")?` and `"clay"` overrides to see geometry without materials.
