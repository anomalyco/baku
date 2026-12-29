# Deformation, exposure and GPU dynamics

## Shutter and camera travel

`camera(50.0).exposure(0.5)` gives a centered 180° shutter in **frame units**. `Camera.interval(0.0,0.5)` opens on the frame; `interval(-0.5,0.0)` closes on it. BSG1 accepts centered, leading or trailing intervals. Zero disables blur. `Film { shutter: 0.25 }` overrides the shot; zero inherits it. The C fields are `BaCamera.shutter`, `shutter_open`, `shutter_close` and `BaFilm.shutter`. Zero-initialize C structs.

Shots cut by default. Put `.glide()` on the destination camera to interpolate its pose from the previous shot. Baku samples camera and object transforms, fixed-topology skin/morph/cloth positions, and native liquid vertex velocities across the exposure. A cut doesn't create a camera streak. Rain ribbon length has a separate `Rain.shutter_angle` in degrees. Match simulation fps to playback fps.

## Mesh data

```blood
let p = s.plane("Sheet",2.0,2.0)?
p.attribute("wet",.Point,1,[0.0,0.5,0.7,1.0])?
let lift = p.shape_key("Lift",[-1.0,-1.0,0.0, 1.0,-1.0,0.0, 1.0,1.0,0.3, -1.0,1.0,0.3])?
lift.key(0,0.0)?.key(12,1.0)?
p.visibility(baku.Visibility { rays: 31 })?
```

Attribute domain `.Point`, `.Corner` or `.Face` takes one scalar, XYZ or RGBA tuple per element **before** fan triangulation. The worker receives RGBA; scalar values replicate across RGB. Face values expand to corners so adjacent polygons can differ. Read the same name on an `attribute` node. Shape targets are absolute local positions in basis order. Relative deltas add; `lift.set(0.5)?` clears its animation. Finish topology edits first.

`Visibility` defaults to rays 63, `holdout: false`, `shadow_catcher: false`. Add bits camera 1, diffuse 2, glossy 4, transmission 8, volume scatter 16, shadow 32. Use 31 for no shadow or 8 for a transmission-only card.

## GPU bakes

Bakes are synchronous, include frame zero, hold the last sample and support reverse seeks. Configure animated pins and collider transforms before baking. The solver enforces its numerical and adapter limits; the wrappers use caller-sized buffers.

```blood
let flag = s.plane("Flag",1.0,1.0)?.at(-1.0,0.0,1.5)?.rot(1.570796,0.0,0.0)?
let floor = s.box("Floor",4.0,4.0,0.1)?.at(0.0,0.0,-0.05)?
let ball = s.sphere("Ball",0.2,32)?.at(0.5,0.0,1.0)?
let bodies: [baku.Body; 2] = [floor.body(0,[2.0,2.0,0.05],0.0),ball.body(1,[0.2,0.0,0.0],0.5)]
s.rigid(baku.Rigid { frames: 48 },bodies)?
flag.cloth(baku.Cloth { frames: 48, wind: [0.0,-3.0,0.0] },[0.0,0.0,1.0,1.0],[floor.id,ball.id])?
```

- Cloth: one pin weight per point. `fabric` 0–6: cotton twill, denim, wool coat, silk, leather, jersey, linen. `4294967295` uses custom mass, compliance, drag, lift and friction. Use a tessellated mesh for wrinkles.
- Garments: `s.wardrobe(baku.Wardrobe { garments: [obj.garment(baku.Fabric.linen()).pinned("Shoulders")], bodies: [baku.GarmentBody.mesh(torso)], last_frame: 48u32 })?` solves woven cloth with two-way layers, seams, pleats and wind. Frames are solved when a render asks for them; exposure uses the motion of the solved cloth. See `cloth.blood` and `examples/first_garment.blood`.
- `o.soft_body(clothSettings,baku.SoftBody { resolution: 8, material: 4 },pins,colliderIds)?` generates a tetrahedral cage for a closed mesh. Presets 0–5: flesh, muscle, foam, silicone, jelly, firm rubber. `4294967295` selects custom SI coefficients.
- Rigid shape 0 box (world half extents), 1 sphere (radius), 2 capsule (radius, half segment), 3 hull, 4 triangle mesh. Mass 0 follows a static or keyed pose. Dynamic objects must be unparented and unkeyed. Velocity is m/s; angular velocity is rad/s.
- `s.curves("Line",material,[0.0,0.0,0.0, 0.0,0.0,0.3, 0.04,0.0,0.6],[0.01,0.006,0.001],[0,3])?` creates native Cycles strand keys. Offsets begin at zero, end at total keys and delimit strands of at least two points. Radius is per point. Wire `hair_bsdf` or `principled_hair_bsdf` to `surface`.
- For variable-length XPBD-Cosserat hair & fur dynamics (deforming-mesh root binding, unlimited spheres/capsules/BVH triangle-mesh colliders, curl memory, strand-strand volume/clumping/cohesion), use `strands.hair_groom(baku.HairGroom { frames: 48, ... }, skin_id, spheres, capsules, collider_ids)?` (pass `baku.NO_SKIN_MESH` for rigid attachment), `strands.hair_settle(...)` for one-shot static equilibrium settling, and `strands.fur_children(skin.id, mat, "Fur", layers, density, part_ids)?` for multi-layer undercoat/guard/whisker/hair child curves. Legacy uniform 16/32/64/128-segment `strands.hair(baku.Hair { ... }, spheres)?` remains supported with uncapped guide and sphere counts.

## Deep snow, powder and cling

Key every solid first, then declare snow last; snow frame `n` matches film frame `n`. Layer a thick settled bed (`covers` with `snow_powder()` or `snow_packed()` material index) under a `SnowPowder` surface layer, and use `.with_cling(amount)` on mesh, deforming-mesh and actor solids so snow clings to moving surfaces and is carried away as clumps:

```blood
let ground = s.plane("Ground",4.0,4.0)?
let board = s.rounded_box("Board",0.9,0.5,0.06,0.012,3)?.at(0.0,0.0,0.28)?
let roller = s.sphere("Roller",0.22,48)?.at(-1.0,0.0,0.24)?
let frame = 0u32
while frame <= 48u32 {
    let t = frame.to_f32() / 48.0
    let _ = board.key_loc(frame, 2.0 * t, 0.0, 0.28)?
    let _ = roller.key_loc(frame, -1.0 + 2.0 * t, 0.0, 0.24)?
    frame = frame + 1u32
}
// `actor` is any bound extension Actor (baku.SnowSolid.actor(actor)).
let snow = s.snow(baku.Snow {
    materials: [baku.snow_powder(), baku.snow_packed()],
    cell: 0.014,
    min: [-1.2, -0.8, -0.05], max: [1.2, 0.9, 1.3],
    last_frame: 48u32,
    solids: [
        baku.SnowSolid.plane_z(0.0).with_grip(0.6, 300.0),
        baku.SnowSolid.deforming_mesh(board).with_grip(0.35, 180.0).with_cling(0.85),
        baku.SnowSolid.actor(actor).with_cling(0.65),
        baku.SnowSolid.mesh(roller).with_grip(0.3, 0.0),
    ],
    covers: [baku.SnowCover.on([ground, board], 0.30).material(1).within([-1.1, -0.7], [1.1, 0.8])],
    wind: .Some { value: baku.SnowWind { velocity: [0.8, 0.2, 0.0] } },
    fall: .Some { value: baku.SnowFall { flakes: 12000u32, accumulation: 1.0 } },
    powder: .Some { value: baku.SnowPowder {} },
})?
s.snow_apply_contact(snow, 48u32)?
```

- `baku.SnowPowder { radius: [0.0008, 0.0035] }` controls the detached powder particles; `snow_powder()` is the soft fresh-depth material, `snow_packed()` the stiffer settled bed.
- `.with_cling(amount)` sets explicit cling `0..1` on mesh, deforming-mesh and actor solids (leaving analytic primitives unchanged). Mesh solids default to `0.0`; deforming meshes and actors with adhesion `>= 120` default from adhesion unless `.with_cling(...)` overrides; `.with_cling(0.0)` disables.
- Tracked cling is emitted as native point cloud `Snow.<idx>.Cling` using the snow look material with `radius`, `random`, `snow_pack`, `snow_wet`, `snow_state` (float color `[pack * 0.55, 0.45, wet, 1.0]`) and `velocity` for motion blur.
- `s.snow_apply_contact(snow, frame)?` solves through `frame` and writes accumulated per-vertex `snow_pack`, `snow_wet` and `snow_stain` point attributes directly onto every registered deforming mesh and actor part mesh. Read them back with `s.snow_vertex_contact(idx, solid)`; the attributes persist and accumulate across subsequent calls.

## Bake textures and inspect the film

```blood
flag.bake(baku.BakeOptions {
    kind: .Diffuse,
    pass_filter: [.Direct, .Indirect],
    width: 1024,
    height: 1024,
    samples: 8,
    device: "GPU",
    frame: .Some { value: 7u32 },
    margin: 4,
    format: .Png16,
    path: "flag.png",
    image_name: "Flag_Diffuse",
})?
```

`Obj.bake(opts)` and `s.bake_object(target, opts)` bake one object into an image; `s.bake_selected_to_active(target, sources, opts)` bakes high-poly `sources` onto `target`. All require a UV mesh (or `unwrap: true`) and freeze shutter motion. `BakeOptions` carries `kind: BakeType`, `pass_filter: Vec<BakePassFilter>`, `uv_layer`, `width`, `height`, `samples`, `margin`, `margin_type: BakeMarginType`, `normal_space: BakeNormalSpace`, `normal_swizzle`, `material_slots`, `device`, `format: BakeFormat`, `path`, `image_name`, `frame: Option<u32>`, `unwrap` and selected-to-active cage settings.

- `BakeType` has all 12 passes: `.Combined`, `.Diffuse`, `.Glossy`, `.Transmission`, `.Ao`, `.Shadow`, `.Emit`, `.Environment`, `.Normal`, `.Roughness`, `.Uv`, `.Position`.
- `BakePassFilter` selects `.Direct`, `.Indirect`, `.Color`, `.Diffuse`, `.Glossy`, `.Transmission`, `.Emit`; `BakeNormalSpace` picks `.Tangent`, `.Object` or `.World`; `BakeMarginType` picks `.Extend` or `.AdjacentFaces`; `BakeFormat` picks `.Auto`, `.Exr32`, `.Png16` or `.Png8`.
- `image_name` creates or updates a named scene image datablock and `material_slots` limits the bake to chosen material slots. On the CLI use `ba bake`. Use a lit scene for diffuse.

Snow export: `let snow = s.snow(baku.Snow { ... })?` then `let mesh = s.snow_materialize(snow, frame, "Snow")?` materializes the solved cover as a mesh with `snow_state`, `snow_stain` and `snow_glaze` color attributes at that frame, and `s.snow_bake_maps(snow, frame, baku.SnowBakeOptions { ... })?` writes its `height`, `normal`, `delta`, `stain` and `soak` maps; on the CLI use `ba bake.snow`.

`s.render_aovs(film,7,"beauty,normal,depth,albedo","check.exr")?` requests a multilayer EXR. Other worker channels: `alpha`, `emission`, `diffuse_direct`, `glossy_direct`, `transmittance`, `holdout`. Use separate `s.render_aovs(film,7,"ao","ao.png")?` and `"clay"` calls for material overrides. These also accept EXR. Render the same frame to compare contacts against lighting. `examples/diagnostics.blood` runs the GPU solves, a bake and all three diagnostics in the caller's directory.
