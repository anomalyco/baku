---
name: baku
description: Native 3D engine in Blood 0.0.30. Use `ba run` for scenes, modeling, procedural geometry, motion, GPU physics, look-dev, QA and Cycles/Workbench rendering, and `ba edit` for MP4s, contact sheets and audio.
---

# Baku

**Everything is authored in Blood 0.0.30 (`ba run`) and assembled with `ba edit`.** Scenes, procedural geometry, instancing, point clouds, motion, GPU physics, shaders, baking, QA, contact sheets, audio mixing, and MP4 delivery all run natively through `ba`.

Conventions: `use baku;`, Z-up, SI metres, XYZ Euler radians, scene-linear RGB (`baku.srgb`). `ba run` caches compiles, rolls back atomically on error, runs inline QA, and enables OIDN. For Blood language syntax, run `blood guide` or load the `blood` skill.

## From a question to a shot

1. **Discover.** Run `ba guide` for the section and extension index, `ba guide <section>` for exact flags and signatures, `ba guide <ext-id> [topic]` for extensions, or `ba search <q>` / `ba describe <cmd> [--full]`.
2. **Build and block warm.** Open one `--session NAME` and block with `--preset workbench`. Iterate in place with tiny stdin edits (`ba run -`) using `s.object(name)?`, `s.find_material(name)?`, and `s.find_light(name)?`. End builds with `s.lint()?`.
3. **Render finals.** Save with `session.save`, render Cycles stills or sequences on GPU (or `ba run --cloud-only` / `ba farm`), and shut down the session with `session.shutdown`.
4. **Assemble and check.** Build labeled contact sheets with `ba edit sheet`, mix/master audio and conform MP4s with `ba edit conform`, and inspect outputs with `ba edit inspect` / `ba edit verify`.

```sh
ba run build.blood --session s01 --preset workbench --render block.png
ba run - --session s01 --preset workbench --render check.png <<'EOF'
use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object("Hero")?.at(0.2, 0.0, 0.5)?
    s.shot(baku.Shot { frame: 12u32, name: "Close", camera: baku.camera(65.0).at(1.0, -2.4, 1.1).look_at(0.2, 0.0, 0.5) })?
}
EOF
ba --session s01 session.save --path shot.blend
ba --session s01 render.frame --device GPU --samples 128 --path final.png
ba --session s01 session.shutdown
```

## What already exists

| Job | Native entry point | Details |
|---|---|---|
| Run scripts & warm sessions | `ba run <file.blood \| dir/ \| -> --session NAME`, `-- key=val` | `ba guide run` |
| Linked masters & asset I/O | `s.link_asset("assets/hero.blend", "Hero", true)?`, `import_blend`, `import_glb`, `export_*` | `ba guide assets` |
| Multi-camera cuts & animation | `s.shot(baku.Shot { frame, name, camera })?`, `.glide()`, `.key_loc`/`.key_rot`, `s.light`, `s.sky` | `ba guide scene` |
| Modeling, LODs & UVs | Primitives, `s.loft`/`s.tube_path`/`s.sweep_with`/`s.extrude_2d`, `baku.spline`/`spline_2d`/`ellipse_ring`, bmesh/modifiers, bevel, UV unwrap/pack, attributes, shape keys | `ba guide shape` |
| Bulk instancing & point clouds | `o.instances_trs`, `o.instances`, `o.instance_velocities`, `s.point_cloud`, `o.point_velocities` | `ba guide shape` · `ba guide scene` |
| Materials, textures & shaders | `baku.pbr`, `s.material`, `Mat.set_extra_*` (glTF extras), UDIMs, `s.graph` / `MatGraph` (Cycles 5.3 nodes) | `ba guide materials` · `ba guide shaders` |
| Baking & lightmaps | GPU PBR/AO/normal/lightmap baking | `ba guide bake` |
| Layered GPU snow & clinging | `s.snow`, `snow_packed`/`snow_powder`, stacked `SnowCover`, `s.snow_look`, `SnowPowder`, `.with_grip`/`.with_cling`, `s.snow_apply_contact`, `Snow.<idx>.Cling` | `ba guide snow` |
| GPU fluids, smoke, rain & coupling | `s.liquid`, `baku.liquid(.Water\|.ArterialBlood\|...)`, `s.couple_snow_liquid`, `s.snow_liquid_coupling` | `ba guide fluid` |
| Cloth, hair, soft-body, rigs & people | `o.cloth`, `s.wardrobe`, `o.hair`, `o.soft_body`, armatures/IK, `baku.humanoid` extension | `ba guide rig` · `ba guide baku.humanoid` |
| Workbench blocking & Cycles render | `--preset workbench`, `baku.Film`, `Film.settings`, `s.render`, `s.render_exr`, `s.render_settings`, `s.color_config`, `render.contact_sheet` | `ba guide scene` · `ba guide run` |
| Look-dev checks: placement, framing & images | `s.lint`, `s.clearance`, `s.overlaps`, `s.views`, `baku.image_stats`, `baku.visual_diff` | `ba guide lookdev` |
| MP4s, contact sheets & audio | `ba edit conform`, `ba edit sheet`, `ba edit stem`, `ba edit master`, `ba edit inspect`, `ba edit verify` | `ba guide edit` |
| LAN & cloud farm, URL extensions | `ba run --cloud-only`, `--ext-source`, `ba farm`, `ba farm ext add`, `ba worker` | `ba guide farm` |

## SDK notes

- Bind unused handles with `let _ = ...`; call `.hide_from_camera()` on frame-crossing lights.
- `m.graph()` and `g.bsdf()` are infallible; `g.node`, `g.noise`, `.float`, `.vec`, and `.input` return `BaError` (`?`).
- Blood syntax: `std.f32.sin/cos/tan/sqrt/abs/atan2/clamp/min/max/pow/floor/ceil/round`, `std.f32.PI/HALF_PI/TAU` (not `std.math`); convert with `.to_f32()/.to_i32()/.to_u32()/.to_u64()` (no `as`); `dbg(x)` writes stderr and returns `x`; `let` is mutable (no `let mut`), no trailing `;`.
- Modeling options (`needs { Baku } fails { BaError }`): `s.loft(name, rings: [Vec<f32>], opts: baku.LoftOptions)?` (`baku.LoftOptions { caps: bool = true, cap_start: Option<bool> = .None, cap_end: Option<bool> = .None, closed: bool = false }`; rings packed XYZ, 1-point end ring = apex); `s.tube_path(name, path: [f32], opts: baku.TubeOptions)?` (`baku.TubeOptions { radius: f32 = 0.08, radii: Vec<f32> = [], radii_xy: Vec<f32> = [], segments: u32 = 24u32, caps: bool = true, closed: bool = false, up: Option<[f32; 3]> = .None }`); `s.sweep_with(name, profile: [f32], path: [f32], opts: baku.SweepOptions)?` (`baku.SweepOptions { scales: Vec<f32> = [], scales_xy: Vec<f32> = [], twist_deg: f32 = 0.0, twists_deg: Vec<f32> = [], caps: bool = true, closed: bool = false, up: Option<[f32; 3]> = .None }`); `s.extrude_2d(name, outline: [f32], holes: [Vec<f32>], depth: f32, opts: baku.ExtrudeOptions)?` (`baku.ExtrudeOptions { z0: f32 = 0.0, caps: bool = true, bevel: f32 = 0.0, bevel_segments: u32 = 1u32 }`); `baku.spline(pts: [f32], segments: u32, closed: bool)?`, `baku.spline_2d(pts: [f32], segments: u32, closed: bool)?`, `baku.ellipse_ring(z: f32, rx: f32, ry: f32, segments: u32)?`.
- Material glTF extras persist in `.blend`/`.glb`/`.gltf`: `m.set_extra_json(json)?` merges top-level keys; `m.replace_extras_json(json)?`; `m.clear_extras()?`; `m.remove_extra(key)?`; `m.extras_json()?`; typed `m.set_extra_f32(key, f32)?`, `set_extra_i64(key, i64)?`, `set_extra_bool(key, bool)?`, `set_extra_str(key, str)?`, `set_extra_vec3(key, [f32; 3])?`, `set_extra_vec4(key, [f32; 4])?`.
- Render settings: `baku.RenderSettings { max_bounces: i32 = -1, diffuse_bounces: i32 = -1, glossy_bounces: i32 = -1, transmission_bounces: i32 = -1, transparent_max_bounces: i32 = -1, clamp_direct: f32 = -1.0, clamp_indirect: f32 = -1.0, adaptive_threshold: f32 = -1.0, denoise_prefilter: str = "" }` (negative/empty keep current; `denoise_prefilter` `"none"|"fast"|"accurate"`; scene-wide `s.render_settings(...)`, one render via `Film.settings`). `baku.ExrOptions { passes: str = "beauty", denoise: bool = false, transparent_film: bool = false }` for `s.render_exr(film, frame, opts, path)?`. `baku.ColorConfig { view_transform: str = "AgX", look: str = "", exposure: f32 = 0.0, gamma: f32 = 1.0, curves: Option<CurveMapping> = .None }` (see `ba guide scene` for `CurveMapping`).
- Full signatures live in `ba guide <section>`, `references/*.md`, and `bindings/blood/*.blood`.