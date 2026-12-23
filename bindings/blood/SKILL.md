---
name: baku-blood
description: Author and verify 3D films in Blood 0.0.19 with Baku's standalone C ABI, GPU liquid, rain, Cycles stills, labeled contact sheets and blend snapshots.
---

# A 3D film is a Blood program

Start with what changes on screen. The nozzle opens, a continuous column climbs, then the crest tears into droplets. Hold one camera through the launch. Cut only when the second camera reveals something new.

**Contact sheets MUST be real 3D Baku Cycles renders produced by the Blood program. NEVER use `generate_image`, painted stand-ins, or a separate 2D reconstruction.** Read both PNGs. A successful build cannot tell you whether the jet touches the metal.

## First proof

From the checkout root on Linux, use Blood **0.0.19**, Clang, Rust, a compute adapter for fluids and a standalone `ba-cycles-worker` with its adjacent libraries and kernels. The helper uses `blood` on PATH or `$BLOOD`. It builds the locked release `ba-ffi`, sets link paths, and loads the Blood package. With an extracted SDK, start in its root; the helper uses `lib/` and writes executables to `bin/`.

```sh
export BLOOD="$HOME/.local/bin/blood"
"$BLOOD" --version
bb=bindings/blood/scripts/baku-blood
"$bb" proof
```

`proof` checks, lints, tests and builds the demo, then runs it with `--sheet`, `--still` and `--save`. Inspect `target/proof/demo_blood_rig{,-sheet}.png` and `target/proof/demo_blood_rig.blend`. The demo requests **OPTIX**. To change devices, use `run` with `--device METAL` or `--device CPU`; this selects the renderer, not the fluid solver.

```sh
"$bb" verify demo_blood_rig
"$bb" run demo_blood_rig --sheet check.png --frames 2,6,7,8,10,12 --columns 3 --size 480x270 --samples 12
"$bb" run demo_blood_rig --still hero.png --at f6 --save hero.blend --samples 128
```

The worker is discovered next to the library in `cycles/`, or on PATH. The helper also checks `~/.local/share/baku/current/lib/cycles/ba-cycles-worker`. To pick a worker for both the helper and direct execution, export `BA_CYCLES_WORKER=/absolute/path/to/ba-cycles-worker` (`BA_CORE_CYCLES_WORKER` takes precedence). The helper accepts `BAKU_CYCLES_WORKER` too.

## Make a film

Use one source under `bindings/blood/examples/` with `namespace baku.<short_name>` and `pub fn main() -> u8`. Copy the complete example below, change the namespace to `baku.my_film` and save as `my_film.blood`. Keep outputs outside the package.

```sh
"$bb" build my_film
target/release/my_film --sheet shot01.png --frames 2,6,10
target/release/my_film --still out.png --at f6 --save scene.blend
```

Frames are absolute integers, `6` and `f6` both mean frame six. `--at` defaults to zero, controls the still and snapshot, and never changes the sheet. Use distinct output paths. A beat labels one exact frame. A shot cuts at its first frame and holds until the next cut. To prove the cut, compare frames 7 and 8. To prove a seek, request `10,2,10`. For long simulations use ascending frames or a native sequence: seeking backwards replays the jet from zero.

```blood
/// Pressure test. Hold the wide through launch, cut to the breaking crest.
namespace baku.demo_blood_rig

priv fn rig(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.13, 0.17, 0.24)?
    let steel = s.material("Turned steel", baku.pbr(0.55, 0.61, 0.67, 0.94, 0.23).noise(170.0, 0.045))?
    let rubber = s.material("Graphite", baku.pbr(0.023, 0.032, 0.047, 0.38, 0.34))?
    let red = s.material("Crimson", baku.pbr(0.38, 0.002, 0.009, 0.0, 0.16))?
    let signal = s.material("Armed", baku.pbr(0.2, 0.01, 0.0, 0.3, 0.2).emit(1.0, 0.015, 0.002, 2.5))?
    s.plane("Deck", 80.0, 80.0)?.mat(rubber)?
    s.box("Backdrop", 30.0, 0.1, 14.0)?.at(0.0, 4.0, 6.0)?.mat(rubber)?
    let base = s.cylinder("Mount", 0.34, 0.065, 128)?.at(0.0, 0.0, 0.033)?.mat(steel)?
    s.tube("Seal", 0.29, 0.18, 0.045, 128)?.on(base)?.at(0.0, 0.0, 0.05)?.mat(rubber)?
    for i in 0..8 {
        let a = i.to_f32() * 0.7853982
        s.cylinder("Bolt $i", 0.025, 0.032, 6)?.at(0.244 * std.f32.cos(a), 0.244 * std.f32.sin(a), 0.12)?.mat(steel)?
    }
    s.tube("Sleeve", 0.18, 0.068, 0.15, 128)?.at(0.0, 0.0, 0.14)?.mat(steel)?
    s.tube("Ring", 0.181, 0.17, 0.009, 128)?.at(0.0, 0.0, 0.174)?.mat(signal)?
    s.tube("Lip", 0.117, 0.068, 0.065, 128)?.at(0.0, 0.0, 0.227)?.mat(steel)?
    s.light(baku.area(95.0, 1.45).at(-1.6, -1.3, 2.4).look_at(0.0, 0.0, 0.6))?
    s.light(baku.area(160.0, 1.1).at(-1.7, 1.3, 2.0).color(0.63, 0.8, 1.0))?
    s.light(baku.area(55.0, 0.7).at(1.8, -0.3, 0.9).temperature(3600.0))?
    let wide = baku.camera(42.0).at(1.15, -3.4, 1.58).look_at(0.15, 0.0, 0.66)
    let close = baku.camera(62.0).at(-0.7, -2.95, 1.2).look_at(0.44, 0.0, 1.24)
    let landing = baku.camera(46.0).at(1.5, -3.75, 2.55).look_at(0.58, 0.0, 0.46)
    s.shot(baku.Shot { frame: 0, name: "Intake", camera: wide })?
    s.shot(baku.Shot { frame: 8, name: "Detail", camera: close })?
    s.shot(baku.Shot { frame: 20, name: "Return", camera: landing })?
    s.beat(baku.Beat { frame: 2, name: "Ignition" })?
    s.beat(baku.Beat { frame: 6, name: "Rise" })?
    s.beat(baku.Beat { frame: 10, name: "Break" })?
    s.beat(baku.Beat { frame: 24, name: "Fall" })?
    s.beat(baku.Beat { frame: 48, name: "Pool" })?
    let burst = baku.Fluid {
        min: [-1.0, -1.5, 0.0], max: [2.5, 1.5, 2.0], grid: [224, 192, 128]
        velocity: [1.25, 0.0, 4.8], radius: 0.063, last: 6, spread: 0.055, turbulence: 0.135
    }
    s.blood_jet(red, burst.at(0.0, 0.0, 0.245).air_shear(150.0, 1.5, 0.32))?
}

pub fn main() -> u8 {
    provide { baku.Baku, std.sys.Host } {
        baku.run_cli(baku.Film { device: "OPTIX", samples: 128 }) { s => try rig(s) }
    }
}
```

## `namespace baku` field guide

Read `bindings/blood/film.blood` for defaults, `cli.blood` for flags and `baku.blood` for the checked low-level API. In the package, `blood map --sig 'baku.*'` lists exact signatures. Use `?` on scene edits, not on pure configuration builders. Objects and materials are scene-local. Meters, **Z up**, XYZ Euler **radians**, linear RGB. Use decimal points for `f32`, integer literals for `u32`. Give each object and material a unique name (up to 63 UTF-8 bytes).

| Need | Call / contract |
|---|---|
| Ownership | `run_cli(Film {…}) { s => try rig(s) }` owns and closes one scene. For manual use: `Scene.new()?`, `defer s.close()?` under `provide { baku.Baku }`. `Scene.handle` is a `BaScene` token. |
| Geometry | `s.box(name,x,y,z)`, `s.plane(name,x,y)` use full dimensions. `s.sphere(name,r,n)`, `s.cylinder(name,r,h,n)`, `s.cone(name,r,h,n)`, `s.tube(name,outer,inner,h,n)` are centered; `n` is segments. Plane includes UVs. |
| Custom geometry | `s.mesh(name,xyz,indices)?.uv(uv)?` takes packed `[f32]` XYZ, `[u32]` zero-based triangle indices, `[f32]` UV pairs per **corner** in index order. |
| Placement | `Obj.at(x,y,z)`, `.rot(x,y,z)`, `.scale(x,y,z)`, `.mat(m)` return the object. `.on(target)` aliases `.parent(target)`; placement is local to that parent. Avoid shear from nonuniform parent scale plus child rotation. |
| Keys | `.key_loc(frame,x,y,z)`, `.key_rot(frame,x,y,z)` interpolate linearly and hold the endpoint values. Keys override the static channel. |
| Surface | `s.material(name,pbr(r,g,b,metallic,roughness))?` → `Mat`. `Pbr.emit(r,g,b,strength)` and `.noise(scale,bump)` build shader nodes. Set `transmission` with `Pbr { transmission: 0.3, ..base }`. `m.texture(path)?` attaches one sRGB base-color image. Use a UV plane just above a surface for a rectangular decal. |
| World | `s.sky(r,g,b)?` sets constant radiance. `s.atmosphere(sun_elevation,sun_rotation,aerosol,strength)?` selects a Cycles multiple-scattering sky. Last call wins. |
| Camera / edit | `camera(lens_mm).at(x,y,z).look_at(x,y,z).dof(focus_m,fstop)` → `Camera`; omit `.dof` for pinhole. `s.shot(Shot { frame,name,camera })?`, `s.beat(Beat { frame,name })?`. Start at frame 0. |
| Light | `s.light(l)?` with `area(energy,side)`, `sun(energy,angle)`, `point(energy,radius)` or `spot(energy,angle,blend)`. Chain `Light.at`, `.look_at`, `.color(r,g,b)`, `.temperature(kelvin)`. First explicit light replaces the default. |
| Liquid | `s.blood_jet(m,jet)?` = `s.jet("blood",m,jet)?`. `Fluid { min,max,grid,fps,origin,velocity,radius,first,last,spread,turbulence }` fields are optional. `.at(x,y,z)` sets the mouth. `.air_shear(rate,weber,eject)` controls stripping; rate 0 disables it. Spread is the cone half-angle; turbulence is an RMS velocity fraction. `first..=last` are emission steps, frame 0 is the initial state. |
| Rain | `s.blood_rain(m,baku.Rain { drops: 2400 }.puddle(x,y,z,rx,ry))?`. `Rain` also takes `seed`, `fps`, `rate_mm_hr`, `min`, `max`, `wind`. Puddle radii are semi-axes; omit `.puddle` for airborne drops only. |
| Playback | `s.sequence(m,directory)?` reads a native liquid/spray sequence by its original frame numbers. Request only frames available in the take. Each jet or rain source has its own domain. Mesh props are not automatic colliders. |
| Output | `Film { width,height,samples,device }` defaults to 960×540, 32 samples, CPU. `s.render(film,path,frame)?`, `s.contact_sheet(film,path,ContactSheet { frames: [2,6,10], columns: 3 })?`, `s.save_blend(path,frame)?`. PNGs are rendered by Cycles. The blend is a flattened frame with evaluated geometry, the active camera and first lamp as a point; image-linked materials require BSG1 export. Keep the program as the editable timeline. |
| Lower level | `scene_new`, `scene_open_blend`, `scene_add_mesh`, `scene_set_transform`, `scene_export_bsg1`, `scene_save_blend`, `scene_free`, `geonodes_eval`, `anim_eval_frame`, `render_bsg1`, `render_bsg1_with_options` (EXR/AOV). Wake masks: `fluid_create`, `fluid_step_ns`, `fluid_mask_len`, `fluid_read_mask`, `fluid_free`. `BaError.status` is the C status; read `last_error()` before another native call clears it. |

## Judge the next pass

- **Lost jet:** Check the mouth against the domain bounds and nozzle lip. A cell should be smaller than the radius. Keep the same grid, frame rate and seed while comparing lighting. Increase `turbulence` for breakup, `rate` for fine spray. The preset sets the physics; `Mat` sets the visible color.
- **Flat steel:** Place a broad area reflection across the rim, then turn off that light once to confirm the glint moves. Check the cut for a visible white light panel. Fix framing before raising samples.
- **Missing frame:** Read the first `Baku (status)` message. Verify the worker and requested device, frame range, and output directory. A CPU render still needs a compute adapter for a live GPU fluid. Save proofs under `target/` and report frame numbers, device, samples, and what you actually saw.
