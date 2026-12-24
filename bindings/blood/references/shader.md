# MatGraph: build the material the camera needs

`let g = s.graph("Steel")?` creates a material. `let g = existing.graph()` edits a PBR material. `g.mat` assigns it; `g.bsdf()` addresses its original Principled node (1). Every `ShaderNode` setter returns the destination node. No serialized graphs or caller-managed node storage.

## Rust, wear, contact grime and relief

```blood
let g = s.graph("Weathered steel")?
let n = g.node("noise_texture")?.float("scale",6.0)?.float("detail",7.0)?.flag("use_normalize",true)?
let rust = g.node("color_ramp")?.ramp([0.42,0.51],[0.34,0.065,0.015,1.0, 0.31,0.38,0.42,1.0])?.input("fac",n,"fac")?
let ao = g.node("ambient_occlusion")?.int("samples",4)?.float("distance",0.15)?.input("color",rust,"color")?
let wear = g.node("map_range")?.float("from_min",0.42)?.float("from_max",0.55)?.float("to_min",0.8)?.float("to_max",0.21)?.flag("clamp",true)?.input("value",n,"fac")?
let pits = g.node("bump")?.float("strength",0.3)?.float("distance",0.018)?.input("height",n,"fac")?
g.bsdf().float("metallic",0.8)?.input("base_color",ao,"color")?.input("roughness",wear,"result")?.input("normal",pits,"normal")?
let part = s.rounded_box("Housing",1.0,0.5,0.8,0.03,5)?.mat(g.mat)?
part.decal("bindings/blood/examples/gauge.png",baku.Decal { size_x: 0.5 })?
```

Run `ba run bindings/blood/examples/shader_decal.blood --session shader_decal --still target/proof/shader-decal-wetblood.png --at f11 --samples 192 --device OPTIX` from the checkout root after creating `target/proof`. The example uses a transmission-only bounce card, so the red through the thin jet reads separately from the white reflected highlights.

## Splatter mask

Use a point attribute from the simulation or a texture on UVs. A tight pair of stops selects the impact islands. Mix the closures to preserve different roughness values.

```blood
let mask = g.node("image_texture")?.image("splatter.png")?.text("colorspace","Non-Color")?
let cut = g.node("color_ramp")?.ramp([0.48,0.53],[0.0,0.0,0.0,0.0, 1.0,1.0,1.0,1.0])?.input("fac",mask,"alpha")?
let wet = g.node("principled_bsdf")?.vec("base_color",[0.16,0.002,0.002])?.float("roughness",0.022)?
let mix = g.node("mix_shader")?.input("closure1",g.bsdf(),"BSDF")?.input("closure2",wet,"BSDF")?.input("fac",cut,"alpha")?
g.output("surface",mix,"closure")?
```

For a scalar attribute use `g.node("attribute")?.text("attribute","wet")?` and its `fac` output. For a closed medium use `g.output("volume",g.node("volume_absorption")?.vec("color",[0.94,0.1,0.1])?.float("density",12.0)?,"volume")?`. For displacement use the `displacement` node and socket, `g.output("displacement",disp,"displacement")?`.

## Socket contract

- Names are case-sensitive: `BSDF`, `UV`, `IOR` on glass, `ior` on Principled. Use `.float`, `.int`, `.vec`, `.flag`, `.text` (strings and enums), `.image` (image, environment, IES), `.ramp` and `.input(inlet,source,outlet)`. `math` takes `math_type`, `value1`, `value2`; `mix` uses `mix_type`, `color1`, `color2`, `fac`. Numeric casts follow Cycles; closures only connect to closures.
- `.ramp` takes any nonempty, sorted list of normalized positions and four linear RGBA floats per stop. These are sampled into Cycles' 257-entry LUT. `float_curve` uses red; `rgb_curves` and `vector_curves` use RGB. Use `min_x`, `max_x`, `extrapolate` for curve domains.
- Replacing a link or constant is a live edit. The original nodes remain addressable. Export prunes disconnected branches. Call `s.lint()?` before rendering. Snapshot saves retain basic writer values; BSG1 and the program carry the graph.
- The compact and reflected socket tables are `crates/ba-scene-graph/src/shader/{registry,reflected}.rs`. Aliases: `color_ramp` → `rgb_ramp`, `tex_coord` → `texture_coordinate`, `mix_shader` → `mix_closure`, `add_shader` → `add_closure`, `bright_contrast` → `brightness_contrast`, `volume_absorption` → `absorption_volume`, `volume_scatter` → `scatter_volume`. The worker's dump also includes internal string/closure conversions, implicit output and a disconnected AOV writer; these aren't material graph nodes in this ABI.

## Project a dial, stencil or label

`part.decal(path,baku.Decal { face: 0, at_u: 0.5, at_v: 0.55, size_x: 0.4, rotation: 0.12 })?` returns a parented, shadow-disabled overlay. Local faces 0–5 project toward front (−Y), back (+Y), left (−X), right (+X), top (+Z), bottom (−Z). Use `6 + polygon_index` for one polygon. U,V locate the center in the projected bounds. Size is in local metres; zero on either axis derives it from the image. Two positive sides aspect-fit inside that rectangle. Rotation is CCW radians. Supply an alpha PNG for cutouts. Project after modeling, at unit scale; an overlay follows the object's pose, not a later topology edit.
