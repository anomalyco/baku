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

## Bulk instances and point clouds

Exact signatures (see also [geometry](geometry.md#bulk-instances-and-point-clouds)):

- `Scene.instances(s: Scene, name: str, prototype: Obj, transforms: [f32]) -> Obj` and `Obj.instances(o: Obj, name: str, transforms: [f32]) -> Obj`: packed row-major 3x4 affine transforms (12 floats each).
- `Obj.instances_at(o: Obj, name: str, positions: [f32]) -> Obj`: packed xyz, identity rotation, unit scale.
- `Obj.instances_trs(o: Obj, name: str, positions: [f32], rotations: [f32], scales: [f32]) -> Obj`: packed xyz; rotations empty or XYZ Euler radians (`3*N`); scales empty, uniform (`N`) or xyz (`3*N`).
- `Obj.instances_quat(o: Obj, name: str, positions: [f32], quats: [f32], scales: [f32]) -> Obj`: same with xyzw quaternions (`4*N`).
- `Obj.instance_ids(o: Obj, ids: [u32]) -> Obj`, `Obj.instance_colors(o: Obj, rgba: [f32]) -> Obj`, `Obj.instance_velocities(o: Obj, velocities: [f32]) -> Obj` (local-space m/s, motion blur).
- `Scene.point_cloud(s: Scene, name: str, positions: [f32], radii: [f32]) -> Obj`: packed xyz and one non-negative radius per point; `Obj.point_colors(rgba: [f32]) -> Obj`, `Obj.point_random(values: [f32]) -> Obj`, `Obj.point_velocities(velocities: [f32]) -> Obj` (m/s, motion blur).

```blood
let post = s.cylinder("Post",0.08,2.4,16)?.at(0.0,0.0,1.2)?
let posts = post.instances_trs("Posts",[0.0,0.0,0.0, 2.0,0.0,0.0],[0.0,0.0,0.0, 0.0,0.0,1.5708],[1.0,0.75])?
let _ = posts.instance_velocities([0.0,0.0,0.0, 0.4,0.0,0.0])?
let dust_mat = s.material("Dust",baku.Pbr { base_color: [0.8,0.8,0.8] })?
let dust = s.point_cloud("Dust",[0.0,0.0,0.5, 0.2,0.1,0.6],[0.05,0.02])?.mat(dust_mat)?
let _ = dust.point_velocities([0.0,0.0,0.0, 0.1,0.0,-0.2])?
```

## Match a target image's camera

1. **Fit from targets:** `let cam = s.camera_fit(targets, film, azimuth, elevation, fill, lens)?` frames a set of objects from a spherical direction and returns the fitted `Camera`. `s.camera_ex(baku.CameraEx { ... })?` keys an explicit pose; `cam.project(film, xyz)?` and `cam.unproject(film, xyd)?` convert between world points and render pixels (no mirror tracing).
2. **Judge by the render:** render the frame, then compare against the reference with `baku.image_diff(reference, render, heatmap)?`, `baku.image_stats(path)?` and `baku.visual_diff(...)?` ([Read the metrics](diagnosis.md)). Move content right/down and check the diff bbox before changing the lens.
3. **Spatial checks without a render:** `s.overlaps([a, b])?`, `baku.clearance_exact(a, b)?` / `s.clearance(a, b)` and `obj.section(origin, normal)?` measure contacts, coverage and slices on the real mesh.
4. **Separate light from local changes:** compare `image_stats(...).mean_luma`, `clipped_pct` and `std_luma` before chasing a residual with more lighting edits. Render the same frame with `s.render_aovs(film, frame, "ao", "ao.png")?` and `"clay"` overrides to see geometry without materials.
