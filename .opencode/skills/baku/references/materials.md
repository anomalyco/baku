# Materials: read the reflection

Evaluate a curved sample under a long white reflection before changing the whole set. A painted steel plate is a dielectric over metal; reserve metallic response for exposed metal. Wetness narrows a second reflection. Preserve roughness variation under the coat.

```blood
let finish = baku.Pbr {
    base_color: baku.srgb(0.42,0.49,0.54), metallic: 0.9, roughness: 0.32
    coat: 0.6, coat_roughness: 0.09, ior: 1.5, specular: 0.5
}
let deck = s.material("Scuffed steel",finish)?.albedo_map("steel.png")?.normal_map("n.png",0.45)?.roughness_map("r.png")?.metallic_map("m.png")?.uv_scale(5.0,3.0)?
s.plane("Deck",5.0,3.0)?.mat(deck)?
```

- `linear(r,g,b)` passes linear values through. `srgb(0.5,0.5,0.5)` decodes to about 0.214. Never decode maps manually. Albedo and `emission_map` use sRGB; normal, roughness and metallic use Non-Color. A connected map replaces its socket value. Set `emission_strength` for luminous maps.
- Plane has UVs. For `s.mesh(name,xyz,indices)?`, supply packed XYZ and zero-based triangles, then `.uv(uv)?` with one UV pair **per corner**, in index order. Imported active UVs travel with the asset. Use `.noise(scale,bump)` for procedural relief without UVs.
- `Pbr` exposes `aniso`, `sss`, `transmission`, `emission`, `emission_strength` and `thin_wall` (0/1). A closed volume absorbs per channel at `(1 − volume_absorption_color) × volume_absorption_density`. Scattering is `volume_scatter_color × volume_scatter_density`; both are per metre. Test thickness against a bright edge. An open interface has no reliable exit hit.
- For simulated liquids start with [native optics](fluid.md). An explicit material replaces the whole layered look, including the rain alpha shader.
- Material glTF extras persist in `.blend` and `.glb`/`.gltf`: `m.set_extra_json(json)?` merges top-level keys, `m.replace_extras_json(json)?` replaces the object, `m.clear_extras()?`, `m.remove_extra(key)?`, `m.extras_json()?`, and typed `m.set_extra_f32(key, f32)?`, `set_extra_i64(key, i64)?`, `set_extra_bool(key, bool)?`, `set_extra_str(key, str)?`, `set_extra_vec3(key, [f32; 3])?`, `set_extra_vec4(key, [f32; 4])?`. Non-empty keys, finite floats, JSON object only.

## Snow look

Use `let snow_mat = s.snow_look()?` for static snow banks, terrain and boughs so they match the simulated snow in one call. It shades the built-in `Snow.Look` graph: granular bright dry powder darkens, tightens and glosses as `snow_pack`/wetness rises, forming compacted, damp troughs, then slush/refrozen glaze. For a custom copy tweak brightness, relief or sparkle with `s.snow_look_ex(baku.SnowLookOptions { name: "Snow.Custom", tint: [1.0,1.0,1.0], grain: 1.0, grain_scale: 1.0, sparkle: 0.018, sparkle_intensity: 1.0, roughness_scale: 1.0, sss_scale: 1.0 })?`.

Optional zero-default point attributes (static meshes stay crisp dry white snow without them): `snow_pack` (0..1 compaction, combined with `snow_state` red), `snow_wet` (0..1 damping), `snow_stain` (RGBA, or RGB with `snow_stain_fac`), `snow_grit` (0..1 dirt + bump), `snow_glaze` (color attribute, red channel = ice glaze coat). Random-Walk subsurface scattering has an icy blue radius and reaches the smallest crumbs.

## Raw pixels, UDIM and named UVs

Images belong to a scene. Upload tightly packed, **top row first**, four components per pixel. Blood checks slice length before calling the ABI; the scene copies the pixels so the source slice can be reused. Cycles receives native pixels via the scene arena. Choose an OCIO space from the worker config (e.g. sRGB, Non-Color, Linear Rec.709, ACEScg). Alpha is straight, premul or none; none ignores the fourth channel.

```blood
let paint = s.image_from_rgba8("Bands",2,1,[255,85,12,255, 0,110,120,255],baku.ColorSpace {})?
let hdr = s.image_from_rgba32f("Lamp",1,1,[4.0,0.7,0.2,1.0],
    baku.ColorSpace { space: "Linear Rec.709", alpha: "premul" })?
let m = s.material("Enamel",baku.Pbr { emission_strength: 0.2 })?
m.map_image(0,paint,1.0)?.map_image(4,hdr,1.0)?
let prop = s.box("Shell",0.18,0.06,0.11)?.uv_unwrap("UVMap","box",0.01)?.mat(m)?
prop.uv_unwrap("Lightmap","angle",0.025)?.uv_unwrap("DetailUV","smart",0.02)?
```

- `map_image` channels: 0 base color, 1 tangent normal, 2 roughness, 3 metallic, 4 emission. Strength scales the signal or controls the normal map. Use Non-Color for data. In a graph, use `g.node("image_texture")?.image_id(paint)?.uv_map("DetailUV")?`, then link its color. `uv_map` selects the active UVMap or the named vector attribute.
- `obj.uv_named("DetailUV",uv)?` takes two floats **per face corner**, including seams. Model before assigning layers. `UVMap` is active; additional layers are independent. `box` overlays axis projections for repeating surfaces. `smart` packs signed axis projections; concave parts can overlap. `angle` packs separate face-local charts for baking. Margin is a fraction of each chart cell, 0 to <0.5. Inspect seams before final baking.
- To use sparse UDIMs, call `s.image_udim("Tiles",[baku.Tile { number: 1001, image: a },baku.Tile { number: 1012, image: b }],baku.ColorSpace {})?` and bind that image. Use distinct tile numbers and single-image sources. The set supplies the shared color and alpha interpretation. UV (0,0) starts 1001; +1 U advances one tile and +1 V advances ten.

## From photos to albedo

Use sRGB RGBA8 photos. Each step returns a new image; only `save_png` writes it. The quad uses oriented pixel centres in TL, TR, BR, BL order. This example assumes a 1024×768 photo of a front-facing subject:

```blood
let raw = s.image_load("front.png",baku.ColorSpace {})?
let rect = raw.texture_extract([0.0,0.0, 1023.0,0.0, 1023.0,767.0, 0.0,767.0],1024,768)?
let front = rect.texture_delight(0.85,0.6)?
let baked = prop.texture_project("Lightmap",[
    baku.Photo { image: front, eye: [0.0,-0.5,0.0], target: [0.0,0.0,0.0], focal: [1200.0,1200.0] }
],1024,12)?
baked.albedo.save_png("albedo.png")?
```

`texture_delight(strength,specular_suppress)` attenuates broad illumination and highlights; both settings run 0–1. Pass all calibrated views in one list. Focal lengths and optional `center` (set `custom_center: true`) are in pixels after rectification. For parallel rays specify `ortho_width` in metres instead of focal. Use a nonparallel `up` vector, e.g. +Y for a top photo. The baker uses the evaluated mesh, UV seams, visibility and view-angle weights; check `coverage_pct` before binding `baked.albedo` to the same named layer. The last two arguments are square atlas size and gutter in pixels. For a lit scene's diffuse pass use [Cycles baking](dynamics.md). See [inspection](../examples/inspection.blood) for a complete RAM-to-render example.
