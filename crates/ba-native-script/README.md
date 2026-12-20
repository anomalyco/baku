# Local native documents (opt in)

`ba --native` (or `BA_NATIVE=1`) tries the local engine first. Use
`--native-strict` to make any request that would need the daemon fail with
`error.code = "FallbackRequired"` and `error.details.reason`. `ba --native status`
reports the selected document's committed revision, BSG1 root and entity count.

```sh
ba --native-strict --session demo script - <<'JS'
ba.session.reset();
ba.mesh.cube({name:"Block", size:2});
const part = ba.mesh.boolean({
    operation:"difference", base:"Block", name:"Part",
    cutters:[{type:"cylinder",height:3,radius:0.4,segments:64}]
});
ba.object.remove({object:"Block"});
ba.material.create({name:"Clay",base_color:[0.6,0.25,0.1,1],bump_strength:0.15,noise_scale:25});
ba.object.transform({object:part.object,material:"Clay",location:[0,0,1]});
ba.camera.add({location:[0,-8,3],rotation:[1.3,0,0],lens:45});
ba.light.add({type:"SUN",energy:3,rotation:[0.5,0.3,0]});
ba.session.save({path:"demo.blend"});
ba.export.glb({path:"demo.glb"});
return ba.mesh.inspect({object:part.object});
JS
ba --native-strict --session demo mesh.inspect --object Part
```

Named documents live in the runtime directory under `native/`. A CLI process
locks one document, loads its private authoring draft, and creates a validated
`ba_core::Session` (and its `SceneStore`) for the resulting evaluated snapshot.
Core's mesh directory is immutable, so a new snapshot is built per invocation.
The revision counts committed authoring transactions, and subscribers are zero
for these one-shot processes. There is no background service.

An unported API access poisons the entire draft, even inside `try/catch`.
No native scene or output files are published on fallback. Non-strict mode
sends the **original request** through the usual daemon path. The daemon's
scene is separate: fallback does not import, replace or synchronize an existing
scene. Keep related operations in one script, or explicitly transfer a `.blend`.
The top-level `session.save` route is governed by core's document policy;
use `ba.session.save` inside a native script to write Blender files.

## Native command helpers

Use `ba script FILE`, `ba script -` or `ba script.run --code ...`. `params`,
`console`, `await` and top-level `return` use Baku's pinned Psychoscript VM.
File-carried programs, extensions and legacy operations require the daemon.

- `ba.mesh.cube`, `uv_sphere`, `cylinder`, `plane`, `torus` accept `name`,
  `location`, XYZ Euler `rotation` (radians), `scale`, and Blender primitive
  arguments (`size`, `radius`, `segments`, `ring_count`, `vertices`, `depth`,
  `major_radius`, `minor_radius`, `major_segments`, `minor_segments` as applicable).
  Also available as `bpy.ops.mesh.primitive_<shape>_add`.
- `ba.mesh.boolean` takes `operation`, `base`, `cutters`, `name` as in
  `ba describe mesh.boolean`. Inputs survive; remove construction objects
  before exporting. `ba.mesh.from_buffers` takes `name`, XYZ `positions`,
  triangle `indices`. `ba.mesh.inspect({object:name})` checks topology.
  Add `against:"Other", gap_threshold_mm:2` to measure the surface gap to
  another closed solid (`gap_mm` is null outside the search radius).
- `C.object` / `C.active_object`, `D.objects.get(name)`, `D.objects.remove(obj)`,
  `obj.name`, `obj.location`, `obj.rotation_euler`, `obj.scale`,
  `obj.data.materials.append(material)`. `C` and `D` alias `bpy.context`
  and `bpy.data`. Use `ba.object.transform` and `ba.object.remove` by name.
- `ba.material.create` uses ba-blend's Principled + Noise → ColorRamp → Bump
  recipe (`base_color`, `roughness`, `metallic`, `noise_scale`, `bump_strength`).
  GLB carries PBR factors. Camera (`lens`, mm) and light
  (`POINT`, `SUN`, `AREA`; `energy`, `color`, `size`) via `ba.camera.add`,
  `ba.light.add` or `bpy.ops.object.camera_add` / `light_add`. GLB uses
  `KHR_lights_punctual`; exporting an area light requires fallback.
- `ba.session.reset()`, `ba.session.save({path})`, `ba.export.glb({path})`.
  Use existing parent directories. Exports capture the scene at call time and
  publish by individual atomic renames after the program succeeds.

## Native bpy and mathutils

`bpy`, `D`, `C`, `mathutils`, `Vector`, `Matrix`, `Euler`, `Quaternion`
and `Color` are available as globals. Static imports from `bpy` and
`mathutils` also work. Use `.matmul()` or `.mul()` for matrix multiplication
in JS. `examples/studio.js` builds and saves an animated product shot.

```js
bpy.ops.mesh.primitive_cube_add();
const ob = C.object;
ob.name = "Housing";
const bevel = ob.modifiers.new("Edge", "BEVEL");
bevel.width = 0.04;
bevel.segments = 1;
bpy.ops.object.modifier_apply({modifier: bevel.name});
const paint = D.materials.new("Paint");
paint.use_nodes = true;
paint.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.25;
ob.data.materials.append(paint);
for (const frame of [1, 60]) {
  ob.location.x = frame / 60;
  ob.keyframe_insert("location", {frame});
}
C.scene.frame_set(30);
ba.session.save({path: "product.blend"});
```

- `D.objects`, `meshes`, `collections`, `materials`, `worlds`, `lights`,
  `cameras`, `images`, `curves` (FONT) and `actions` expose native records.
  Link new objects through `C.collection.objects.link(obj)`. `C.scene`
  includes frame range and evaluation, active camera and world, render,
  Cycles and view settings. Multiple cameras and POINT, AREA or SUN lights
  are supported. Mesh objects currently have one material slot.
- `bpy.ops.mesh` adds ico spheres, cones and grids alongside the original
  primitives. Object operators include selection, duplicate, delete, join,
  transform application, shading, lights, cameras, empties and text.
  BOOLEAN uses manifold CSG, including collection cutters. SUBSURF, MIRROR,
  ARRAY, SOLIDIFY, BEVEL, DISPLACE and TRIANGULATE use native geometry
  evaluation. Blender EXACT and native CSG can triangulate differently.
- The node editor stores sockets, links, image users and ramp stops. The
  pinned BSG1 registry supports Principled BSDF, noise, image, 257-entry
  RGB ramp, bump and background. Emission and glass lower through Principled.
  Other node types can be authored but a connected graph outside the
  registry's capabilities requires fallback. PNG is the native image format.
- Key insertion records per-component channels. Frame changes evaluate
  constant, linear or cubic interpolation. Native pose channels do not
  create an armature. Text uses a small extruded ASCII font in BSG1 and
  editable builtin FONT curves in Blender. `.blend` saves layered actions
  and evaluated geometry. GLB has a smaller material and device subset.
- A BANS2 document upgrades on the first committed edit. Keep the newer
  BANS3 sidecar with the newer engine. The `.blend` file remains separate.
