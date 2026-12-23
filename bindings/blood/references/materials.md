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
