# Fluid: choose the solver from the motion

**NEVER fake rain with thousands of cylinder rods or opaque plastic materials.** A drop during the shutter interval, a jet in flight and a millimetre film on a wall require different representations.

| Visible cause | Native surface | Tune first |
|---|---|---|
| Pressurized launch, breakup, solid impact | `s.jet(Fluid)`, `s.blood_jet(Fluid)` | Mouth, velocity m/s, radius, grid pitch, emission window, colliders |
| Finer spray leaving a fast crest | `Fluid.shear: AirShear` | Rate (zero disables shear), Weber threshold, ejection speed factor |
| Airborne rain and impact crowns | `s.rain(Rain)`, `s.blood_rain(Rain)` | Drops, seed, mm/hour, wind, shutter angle, diameter range, splash |
| Stationary wet footprint and ripples | `Rain.pool: Option<Puddle>` | `"blood_pool"` or `"asphalt_puddle"`, center XY, radius XY, road Z, depth mm, wet rim, preroll |
| Broad moving water sheet | `Rain.shallow_water: Option<ShallowWater>` | Grid, origin XY, size, depth, surface Z, drag |
| Wall runoff | `Rain.thin_film: Option<ThinFilm>` | Bottom corner, unit tangents, size, viscosity, surface tension |
| Beads, sliding drops, trails | `Rain.surface_drops: Option<SurfaceDrops>` | `"glass_rain"`, `"blood_on_glass"` or `"oil_beads"`, pane origin, tangents, count, sliding, mist |
| Buoyant smoke | `s.vdb_smoke(baku.VdbSmoke {})?` | Domain, grid, source sphere, density, temperature K, emission rate, threshold. Render directly or call `smoke.save_vdb(path,frame)?`. |
| Repeat an existing liquid/spray take | `s.sequence(directory,.None)?` | Use recorded frame numbers. Preserve cached optics. |

## Pressure and contact

Full solver controls live on `Fluid`: `gravity`, `flip_ratio: .Some(0.98)`, `pressure_iters`, `max_substeps`, `narrow_band`, `preroll`, `meshing: .Some(baku.FluidMeshing { max_vertices: 0, max_triangles: 0, ... })` (`0` = unbounded auto-growing output) and `foam: .Some(baku.FluidFoam { ... })`. Analytic colliders: `FluidCollider.sphere(center, radius, sticky)` and `FluidCollider.capsule(a, b, radius, sticky)`; both support `.with_sticky`, `.with_adhesion` and `.with_friction`.

```blood
let jet = baku.Fluid {
    look: baku.liquid(.ArterialBlood)
    origin: [0.0,0.0,0.26], velocity: [2.7,0.0,3.0], radius: 0.073, last: 13
    min: [-1.0,-1.0,-0.25], max: [2.0,1.0,1.75], grid: [192,128,128]
    colliders: [baku.FluidCollider.mesh(plate,true), baku.FluidCollider.box([0.0,0.0,-0.08],[1.9,1.1,0.08],true)]
    shear: baku.AirShear { rate: 170.0, weber: 1.5, eject: 0.32 }
}
s.jet(jet)?
```

Set the nozzle first. Use several cells across its radius. Frame zero is initial state; `first` and `last` are inclusive emission steps. `spread` is a cone half-angle in radians, turbulence an RMS velocity fraction. The solver checks source overlap. Keep the whole emitter clear of solids while the rendered stream meets the lip. Register each collider explicitly. Mesh colliders freeze the selected world pose at registration; boxes use **half extents**. The final boolean is sticky. Render the last frame before impact and the first redirected frame. Backward seeks replay the simulation.

## Optics and weather

**Wet blood:** Prefer native Beer–Lambert optics. ArterialBlood uses roughness 0.018, clear fraction 0.92, SSS 0.08; ThickBlood uses 0.032 / 0.80 / 0.15. For fresh blood overrides aim for **roughness 0.015–0.03, transmission 0.85–0.95**. Avoid waxy `sss > 0.2` or `roughness > 0.08`. Light through the thin edges before changing absorption. Use `camera(50.0).exposure(0.35)` to integrate native jet velocities. The receiver's `wet_mask → Principled Alpha` feathers the shoreline; thin pools, films and rain sheets disable shadow rays. Inspect the entire contact edge against a midtone floor.

`LiquidLook { preset: "blood" }` selects the native arterial recipe. Also try `"water"`, `"honey"` or `"oil"`. A custom `optics: .Some { value: baku.BeerLambert { … } }` sets the optical coefficients independently of the physical preset. A closed body uses Beer–Lambert absorption, scattering and the preset's subsurface response. Spray uses a separate interface. **Leave `material: .None` on both Fluid and Rain** unless deliberately replacing every layer with one `Mat`.

```blood
s.blood_rain(baku.Rain {
    drops: 12000, wind: [-0.9,0.15], shutter_angle: 145.0
    optics: .Some { value: baku.RainOptics { width: 2.65, opacity: 0.9, glint: 21.0 } }
    pool: .Some { value: baku.Puddle { center: [0.2,-0.4], radius: [0.84,0.45], z: 0.001 } }
})?
```

`Rain.optics` defaults to the native streak settings. Override tint, width, opacity, roughness and glint; `show_streaks: false` isolates receivers. The active camera faces tapered ribbons whose `rain_weight → Alpha` feathers the tips. Streaks are thin-walled. A blood pool uses a separate coated, transmissive film. Fit its entire irregular shoreline inside the rain domain. Use either puddle or shallow water, and either film or beads, per field. A rain pool is a separate receiver, not conserved jet runoff.
