---
name: baku
description: Native 3D engine in Blood 0.0.26. Use `ba run` for scenes, procedural geometry, motion, GPU physics, look-dev, QA and Cycles/Workbench rendering, and `ba edit` for MP4s, contact sheets and audio.
---

# Baku

**Everything is authored in Blood 0.0.26 (`ba run`) and assembled with `ba edit`.** Scenes, procedural geometry, instancing, point clouds, motion, GPU physics, shaders, baking, QA, contact sheets, audio mixing, and MP4 delivery all run natively through `ba`.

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
| Modeling, LODs & UVs | Primitives, bmesh/modifiers, bevel, UV unwrap/pack, attributes, shape keys | `ba guide shape` |
| Bulk instancing & point clouds | `o.instances_trs`, `o.instances`, `o.instance_velocities`, `s.point_cloud`, `o.point_velocities` | `ba guide shape` · `ba guide scene` |
| Materials, textures & shaders | `baku.pbr`, `s.material`, UDIMs, `s.graph` / `MatGraph` (Cycles 5.3 nodes) | `ba guide materials` · `ba guide shaders` |
| Baking & lightmaps | GPU PBR/AO/normal/lightmap baking | `ba guide bake` |
| Layered GPU snow & clinging | `s.snow`, `snow_packed`/`snow_powder`, stacked `SnowCover`, `s.snow_look`, `SnowPowder`, `.with_grip`/`.with_cling`, `s.snow_apply_contact`, `Snow.<idx>.Cling` | `ba guide snow` |
| GPU fluids, smoke, rain & coupling | `s.liquid`, `baku.liquid(.Water\|.ArterialBlood\|...)`, `s.couple_snow_liquid`, `s.snow_liquid_coupling` | `ba guide fluid` |
| Cloth, hair, soft-body, rigs & people | `o.cloth`, `s.wardrobe`, `o.hair`, `o.soft_body`, armatures/IK, `baku.humanoid` extension | `ba guide rig` · `ba guide baku.humanoid` |
| Workbench blocking & Cycles render | `--preset workbench`, `baku.Film`, `s.render`, `s.render_exr`, `s.render_settings`, `s.color_config`, `render.contact_sheet` | `ba guide scene` · `ba guide run` |
| Look-dev checks: placement, framing & images | `s.lint`, `s.clearance`, `s.overlaps`, `s.views`, `baku.image_stats`, `baku.visual_diff` | `ba guide lookdev` |
| MP4s, contact sheets & audio | `ba edit conform`, `ba edit sheet`, `ba edit stem`, `ba edit master`, `ba edit inspect`, `ba edit verify` | `ba guide edit` |
| LAN & cloud farm, URL extensions | `ba run --cloud-only`, `--ext-source`, `ba farm`, `ba farm ext add`, `ba worker` | `ba guide farm` |

## SDK notes

- Bind unused handles with `let _ = ...`; call `.hide_from_camera()` on frame-crossing lights.
- `m.graph()` and `g.bsdf()` are infallible; `g.node`, `g.noise`, `.float`, `.vec`, and `.input` return `BaError` (`?`).
- Full signatures live in `ba guide <section>`, `references/*.md`, and `bindings/blood/*.blood`.