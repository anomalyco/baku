# GPU liquids

## Opt-in V6 liquid path

Set `"v6":true` in the recipe (`domain.liquid.v6 = true` in Rust). Omitting
the field keeps the previous presets and their serialized defaults. For example:

```sh
ba fluid solve --scene blood_spray --preset blood --frames 48 \
  --recipe '{"v6":true,"pressure_iters":16,"foam":false,"meshing":{"surface_scale":2}}' \
  --out-dir ./v6-jet
```

* **Pressure.** A positive `pressure_iters` is a work budget. V6 uses
  at most `min(budget, clamp(ceil(budget/4),4,6))` V-cycles with a
  relative preconditioned residual stop. The wave regression runs the
  same capped solve. Budgets above 16 and mixtures use adjoint linear
  transfers, rediscretized face conductances and two smoothing pairs.
  Smaller single-phase budgets use constant transfers and a Galerkin
  coarse operator for lower latency.
  A deterministic scan compacts active 8³ tiles. A single workgroup solves
  the 16³-and-smaller tail of the hierarchy. A globally sealed domain
  removes the mean and sets a gauge. With obstacles, connected components
  that do not reach any air or open boundary are balanced and pinned
  separately. Ghost-fluid crossings use θ ≥ 0.1. Pressure and gradient
  use the same per-cell mass-weighted Laplace jump for mixtures.
* **Viscosity.** Active 8³ face bricks solve the symmetric staggered
  stress system with mass-preconditioned CG. `viscosity_iters` is its
  iteration budget; increasing it matters for stiff fluids. If any
  phase has μ dt / (ρ dx²) > 0.01 or yield stress, project both before
  and after stress. Reuse the same coarse operator. The second solve
  preserves the target divergence without repeating the pressure jump.
* **Markers.** Use inverse-mass weighted Jacobi corrections and implicit
  radial pair cohesion in under-resolved regions. Only solitary primaries
  leave grid transfer. Their own swept collision radius follows their
  volume. Overlapping ballistic drops coalesce in the output mesh,
  conserving volume and momentum. Mesh budgets count complete spheres;
  capacity flags report any clipped output. RK3 transports markers
  separately from FLIP momentum and the affine bounds scale with dt.
  A V6 `lip_inlet` becomes active at the corresponding CFL interval.
* **Foam.** Five compliant iterations act tangentially on the interface
  or in 3D within thick foam. Dense bins use seven representatives and
  the full occupancy count. A local MAC estimate allows thin-sheet
  recovery up to 1.5 cells. Exported film is reconciled against the actual
  triangles of the frame when a liquid surface is extracted first.
  V6 `foam:false` skips the secondary pool and all secondary passes on
  every preset including arterial blood. Ballistic primary water is
  independent of this switch. Legacy arterial blood keeps its spray.
* **Surface.** Half-pitch extraction grows the physical 8³ page pool from
  the compacted count. The virtual directory remains dense. The initial
  256-page pool grows with a 25% margin up to the binding and scene limits;
  exhaustion is an explicit error. Reconstruction uses centroid-weighted covariance,
  a particle-centred coverage floor for supported thin sheets,
  volume-normalized ellipsoids and narrow-band morphological
  closing with smoothing. `liquid_live_bytes()` reports allocated buffer
  lengths; `liquid_buffer_bytes()` includes the planned high-water limit.

Run `cargo run --release -p ba-fluid-gpu --example compare_liquid` for
matched warm-frame timings, or `cargo test -p ba-fluid-gpu --test v6_pressure
-- --nocapture` for relative L2 divergence of manufactured waves. Use `BA_FLUID_TIMINGS=1` on Linux for per-stage GPU times and append
`-- --hose` to the benchmark for the 400×210×240 continuous inlet.
Measure wall-clock times separately: timestamp collection adds a readback.


## Start with a recipe or raw values

`ba fluid presets` and `ba.fluid.presets()` return the physical configuration, surface settings and optics for each recipe. Available: `water`, `blood` (`arterial_blood`), `thick_blood`, `slime`, `goo` (`ooze`), `honey`, `oil`, `milk`, `mercury`, `custom`. Staging a scene and choosing a liquid are independent.

```sh
ba fluid solve --scene blood_spray --preset blood --frames 48 \
  --recipe '{"viscosity":0.012,"surface_tension":0.045,"optics":{"roughness":0.031}}' \
  --out-dir ./jet
```

In Rust, deserialize `LiquidRecipe` from these same fields or call `LiquidRecipe::from_preset`, edit `physics`, `meshing` and `optics`, then `apply(&mut domain)` before `init_domain`. Only explicitly supplied leaves replace inherited values, even for `adhesion`, `whitewater` and `meshing`. With no scenario or preset, raw inputs start from `custom`. No kernel selects behavior by preset name.

A render-only change can reuse the cached simulation:

```js
return ba.fluid.load_sequence_frame({
  sequence_dir: "jet", layer: "liquid", frame: 8, object: "Study",
  optics: {roughness: 0.024, micro_ripple_scale: 0.006, specular: 0.54}
})
```

`optics.absorption` is an RGB coefficient in m⁻¹. Alternatively use Cycles' `volume_absorption_density` and `volume_absorption_color` pair (`σₐ = density × (1 − color)`). Velocity and local bending modulate two noise octaves, advected in staggered phases. `foam_strength` scales the surface froth. `materials` still takes an existing material per layer; `auto_material:false` skips automatic assignment.

### Bounded viscosity and turbid surfaces

A custom recipe can use either feature independently. For example, a pigmented suspension:

```json
{
  "preset": "custom",
  "viscosity_zero": 0.32, "viscosity_inf": 0.009, "relaxation_s": 1.4,
  "shear_thinning_index": 0.58, "yield_stress": 0.3,
  "optics": {
    "clear_fraction": 0.22, "clear_ior": 1.35, "clear_tint": [0.97, 0.99, 1],
    "base_color": [0.10, 0.19, 0.31, 1], "absorption": [12, 6, 2],
    "subsurface": 0.85, "subsurface_radius": [0.46, 0.71, 1],
    "subsurface_scale_m": 0.007, "subsurface_anisotropy": 0.4,
    "coat_weight": 0.55, "coat_ior": 1.45, "coat_tint": [1, 1, 1],
    "coat_ripple_scale": 0.015, "coat_ripple_strength": 0.03,
    "heterogeneity_scale_m": 0.05, "heterogeneity_strength": 0.45,
    "color_deep": [0.03, 0.05, 0.11], "color_thin": [0.29, 0.48, 0.66]
  }
}
```

Both viscous solvers evaluate Carreau–Yasuda (a = 2) at the local symmetric strain rate when `viscosity_zero > viscosity_inf > 0` (Pa·s) and `relaxation_s > 0`. Each phase is evaluated before mass weighting. The plateaus bound the viscous contribution; a nonzero `yield_stress` adds a separate regularized stress. To use a preset's original `viscosity` power law, set `relaxation_s:0`. For Newtonian flow also use `shear_thinning_index:1` and `yield_stress:0`.

`clear_fraction:1` uses the original single surface. Smaller values mix a chromatic random walk with a clear dielectric over the Beer–Lambert medium. Body and coat have independent normals. In linear RGB, `color_deep` and `color_thin` surround `base_color`; zero heterogeneity disables this variation. Noise is sampled on both velocity backtraces before crossfading. This is a short-time advection approximation, not persistent particle coordinates. Turbid spray and thin-film layers use a thin wall with a short-path tint instead of a volume.

## Foam and miscible liquids (V5)

```js
return ba.fluid.solve({
  preset:"water", fps:96, frames:48, sequence_dir:"pour",
  domain_min:[-.32,-.16,0], domain_max:[.32,.16,.4], resolution:[128,64,80],
  mixing_rate:0.4, viscosity_iters:6,
  foam:{edge_affinity:1.8, edge_shear_threshold:0.45, dissolve_rate_s:1.2},
  emitters:[
    {id:"pool",shape:{Box:{min:[-.31,-.15,.005],max:[.31,.15,.054]}}},
    {id:"stream",shape:{Jet:{origin:[-.08,0,.32],direction:[.3,0,-1],radius:.02}},
     initial_velocity:[.6,0,-2], continuous:true, end_frame:20,
     phase:{preset:"blood",viscosity:.04,color:[.55,.008,.02],absorption:[2,65,47]}},
    {id:"ribbon",shape:{Jet:{origin:[.09,0,.3],direction:[-.3,0,-1],radius:.023}},
     initial_velocity:[-.5,0,-1.6], continuous:true, end_frame:20,
     phase:{preset:"honey",viscosity:1.2,roughness:.08,transmission_weight:.45}}
  ]
})
```

**Composition.** An emitter without `phase` uses the carrier. A name (`phase:"milk"` or `preset:"milk"` on the emitter) selects a recipe. A phase object can patch that recipe, or patch the carrier if `preset` is absent. Physical keys are `rest_density` (kg/m³), `viscosity` (Pa·s), `shear_thinning_index`, `yield_stress` (Pa), `surface_tension` (N/m), and `mixing_rate` (s⁻¹). Optical keys are linear RGB `color`, RGB `absorption` (m⁻¹), `ior`, `roughness`, and `transmission_weight`. The domain mixing rate also applies to named phases unless overridden. Register phases before stepping.

The model is a single incompressible velocity field with advected composition, not independent immiscible interfaces. A palette holds the carrier and up to three additional recipes. Densities must fit the packed pressure representation and be within 0.2–5× the carrier. Mixed markers reuse the age lane for three 10-bit volume fractions; the fourth is implicit. Read `GpuParticle::phase_fractions()` in first-use order. Morton reorders and marker splits move the payload with the particle. Pure carrier can retire to the grid; non-carrier markers remain resident even at depth. Allow enough slots for them. Only mixed runs allocate the extra 16 bytes per MAC site.

Quadratic P2G deposits mass, volume and partial volumes. Pressure uses volume occupancy and the same face mobility (reciprocal harmonic density) for the stencil and velocity correction. The frozen-RHS implicit viscosity sweeps use mass-weighted local rheology, regularized shear and harmonic coupling. More sweeps improve convergence for thick liquids at small pitches. One deterministic representative per occupied cell participates in a rotating disjoint neighbor matching. Equal and commensurate marker volumes trade whole integer lots of the two most dissimilar species, including donor momentum. An unmatched volume ratio waits for a compatible partner. Rounding changes the rate of transfer, never the amount credited versus debited. Zero rate retains sharp interfaces. A rate in s⁻¹ is a grid-scale relaxation control, not a grid-independent molecular diffusivity.

**Whitewater.** `whitewater:false` disables all secondaries. `foam:false` skips film and bubble generation, density history and the foam scalar track. For water it also removes the secondary pool and spray. Arterial `blood` defaults to ballistic spray only; use `foam:true` to opt in to froth. Oil and mercury disable both by default. The whitewater lifetime caps all particle lifetimes. `nucleation_rate` (s⁻¹ per occupied surface cell, default 0) enables dissolved gas release at exposed interfaces with a smaller bulk source. This is a rate model, not a chemistry solver. `trapped_air_rate` (s⁻¹) scales the mechanical source potentials, `crest_threshold` sets the grid-scaled convexity threshold, `edge_affinity` scales wall production, `edge_shear_threshold` is a relative speed (m/s), and `vorticity_threshold` is in s⁻¹. `clumping` (0–1) controls tangential attraction, short-range repulsion and moving clearings. `dissolve_rate_s` is inverse film lifetime, `bubble_radius_mm` sets the upper end of the bubble spectrum, and `tint` is linear RGB. The rendered 3D particle radius is limited by the grid pitch and `whitewater.radius_max_m`. Check `rejected_births` before increasing emission.

The solver adapts [Ihmsen et al. (CGI 2012)](https://doi.org/10.1007/s00371-012-0697-9) and [Takahashi et al. (2003)](https://doi.org/10.1111/1467-8659.00686) to a MAC grid. It uses local compression, gravity-subtracted impulse, strain Weber number, curvature and curl rather than an SPH neighbor search. Relative wall shear/impact and occupancy hysteresis are subgrid approximations. Thresholds and surfactant lifetime are tunable, not measured chemical constants. The three states are spray (0), surface foam (1), and entrained bubbles (2).

**Playback.** Keep `frame_XXXX.scalars` alongside the unchanged `.bfluid` geometry and the signed index. A final GPU splat samples phase and foam fields at welded mesh vertices. Blender gets `mix_color`, `mix_absorption`, `mix_roughness`, `mix_ior`, `mix_transmission`, `mix_metallic`, `foam_density` (`foam`), `foam_edge` (`edge_foam`), and `foam_age` (s) when applicable. Load both `liquid` and `spray` for the [cinema foam path](docs/CINEMA-FOAM-RESEARCH.md). The surface carries only unresolved coverage. The managed spray graph evaluates floating films as native points and a sparse scattering volume, with closed instances for submerged air and stretched airborne drops. Use nonzero Cycles volume bounces; the importer preserves scene settings. Custom spray shaders keep the instance path. Mixed absorption uses the exit-surface coefficient and traveled ray length; this approximates heterogeneous optical paths without a 3D extinction volume. Carrier scatter is uniform. Pre-V5 manifests keep their legacy material path.

### Whitewater playback and containment

[Four runnable solves](examples/whitewater.js) use narrow-band FLIP, phase transport and whitewater together. Run one per cache directory, then load the `liquid` and `spray` layers at the same frame. The source rates resolve small, fast jets. Playing the resulting samples one per frame at 24 fps gives slow motion.

| `params.shot` | Domain | Physical inputs | Review frames |
|---|---|---|---|
| `beer` | 72 × 72 × 128 | Initial amber fill, lighter incoming ale, CO₂ nucleation, 40 finite sticky wall panels | 1–36 |
| `latte` | 88³ | Espresso 1005 kg/m³, 0.0018 Pa·s; steamed milk 930 kg/m³, 0.025 Pa·s | 1–36 |
| `plunge` | 128 × 64 × 84 | Fresh inflow into denser salt water on both sides of a submerged ledge | 1–36 |
| `marble` | 160 × 80 × 48 | Water, crimson and honey, stirred by a keyed sphere; 1,500:1 viscosity range | 33–72 |

**High-detail foam (v8).** A resident drop now occupies six 32-bit words rather than sixteen. The GPU holds domain-relative UNORM20 coordinates, a UNORM12 radius, binary16 velocity and lifetime, full-precision birth time, and compressed film fraction, density, wall clearance and type. The slot remains the identity. A vacancy ballot can rotate after rejection when the primary range is shorter than the pool. The `million_active_secondaries` hardware test checks that every one of a million slots is live and readable.

The cluster stencil uses direct addressing in Morton order inside 2³ bricks. Occupancy bits skip empty neighbours. There is no per-frame particle reorder, extra sort buffer or slot remapping. Only tangential capillary relaxation is integrated at a coarser cadence (up to 1/120 s when CFL substeps permit); surface tracking and swept contacts still run at every substep. With no secondary pool, phases or colliders, G2P includes the same domain-boundary drift and avoids a second full particle pass.

Set `foam.bubble_radius_mm: 0.45` for the fine distribution (radii 0.08–0.45 mm before fading, subject to the grid and whitewater caps). Larger ocean distributions keep the broken power law. Version 8 halves the Blender sparse volume pitch to `max(0.08 dx, 0.16 r_max)`, where `r_max` is the configured bubble radius in metres. Zero-support records never enter the volume rasterizer. The dense MAC grid does not change resolution. Detached films lose their scattering support and return to ballistic motion. Version 7 files still use their original pitch and clearance allowance.

**Milk pour.** `params.shot: "latte"` keys the *inlet* height, direction and radius. A high, narrow stream penetrates the coffee, then a lower, slower pour leaves buoyant milk closer to the surface. The simulation carries the phase coordinates. Setting `phase.subsurface` opts into a `mix_subsurface` field for the Principled shader and unit-path log-color mixing at the interface. This approximates spectral attenuation, so a partly mixed stroke stays warm instead of turning grey. It is not a spectral transport solver. The phase-independent volume scatter remains unchanged.

Reference points: [La Marzocco on height and microfoam](https://home.lamarzoccousa.com/pouring-latte-art/), [Hepworth et al. on beer bubble-size distributions](https://doi.org/10.1016/S0260-8774(03)00193-6), and [Deane & Stokes on breaking wave entrainment](https://doi.org/10.1038/nature00967). The example parameters are scene inputs, not measurements from those sources.


**Simulation.** The particle slot and birth time identify one continuous trajectory. Liquid and secondary particles share the analytic conservative-advancement sweep. A finite panel ends at its physical lip; there is no radial position clamp. At the final pose the solver evaluates nearby analytic solids again at the particle centre. For more distant solids it uses the grid distance minus the cell half-diagonal as a lower bound. A static triangle band is limited by its voxelization: for sub-cell glass use analytic panels, not an unresolved triangle shell.

**Density history.** After the last drift of each simulation frame, the solver scatters projected film area, carried density and weight onto the spent fixed-point grid. It blends the normalized history with 32% current coverage and gathers it back to the moving slots. This happens even on skipped output frames. It filters the 3D field that drives the OpenVDB rasterizer; Blender does not need to evaluate the previous frame. No history is transferred to a new occupant of a recycled slot. A cubic envelope opens over six simulation frames and closes over the last twelve frames of scheduled life. An open boundary can still remove a particle early.

**Rendering.** Physical radii remain in the 48-byte `.bfluid` record. Version 7 and later manifests authenticate a `spray_XXXX.scalars` companion with `film_radius`, `fog_radius` and `wall_limit`. The embedded `no_mesh` mode uses the liquid sample's companion instead. Keep these files with the manifest. Dense regions transfer coverage from individually visible films to the scattering volume. A three-voxel reconstruction allowance is reserved at solid walls. The closed air and spray instances have their longest axes bounded separately. The volume still needs nonzero Cycles volume bounces.

**Checks.** `swept_glass_and_carried_optics` counts active samples across 36 frames, checks all four sides of a 0.4 mm wall at 10 mm grid pitch, and compares live and out-of-order cached attributes. Its temporal metric is the sum of squared first differences of radius along `(slot, birth time)` tracks, with zero for missing endpoints. It compares raw and rendered radii on the same trajectory. This is a particle metric, not a guarantee of flicker-free denoising. `open_lip_allows_overflow` checks for above-rim transit and liquid and floating films below the rim on the far side. Tear `P-FLUID-GPU-15` varies a thin pane's position within a cell. `three_liquids_conserve_integer_dye_in_the_band` checks both non-carrier populations in integer volume lots at every frame, including splits and pure-water grid handoff.



## Choosing the spatial budget

- Use the pressure pitch for motion. The default `surface_scale:2` samples at half that spacing, with three curvature/bilateral passes and two weighted Taubin pairs. A tight memory or storage-binding budget can lower the effective scale to 1. Read `surface_scale` and `surface_mm` in the receipt.
- Narrow-Band FLIP activates at a budget of one million markers (default: four million). Override with `narrow_band:true|false`. A four-cell collar at free surfaces and solids retains APIC markers. Deeper cells take over their volume and momentum; cells within three of air or a wall seed new markers. `surface_particles_per_cell` defaults to 12. `max_particles` is capacity, not a target population.
- Check `liquid.narrow_band` for culls, reseeds, refinement and unmet demand. A full pool leaves volume with the donor. `live_buffer_bytes` counts allocated liquid and mesher buffers, including staging; `reserved_bytes` allows for maximum readback. Neither is total process VRAM.
- Run `cargo test --locked --release -p ba-fluid-gpu --test v4 -- --include-ignored --test-threads=1 --nocapture` to include the 120-frame splash and full 4M/10M pressure tests. The curvature check samples geometry on the same metric lattice across takes.

## Coating a plate

This dedicated 2D solve allocates no FLIP pool. Key a visible box with the same dimensions and translations for the render. Its lower face must touch the film. The solver moves the conserved depth over the actual bed; a separate gravity-capillary field displaces the mesh and normals. The secondary field cannot add liquid.

```js
return ba.fluid.solve({
  preset: "blood", frames: 96, fps: 112, sequence_dir: "plate", layers: ["shallow_water"],
  colliders: [{
    id: "shoe", shape: {Box: {center:[0,0,.012], half_extents:[.003,.072,.012]}},
    keyframes: [
      {frame:1, translation:[-.14,0,.0008]}, {frame:80, translation:[.10,0,.0008]},
      {frame:96, translation:[.11,0,.024]}
    ]
  }],
  shallow_water: {
    resolution:[512,512], origin_xy:[-.256,-.256], size_xy:[.512,.512],
    surface_z:.0032, base_depth_m:.0032, drag_rate:15, substeps_per_frame:12,
    capillary: {
      pool:{center:[-.018,.006], radii:[.122,.088]}, driver:"shoe",
      grout:{spacing:[.121,.092], offset:[.055,.006], width_m:.007, depth_m:.0021},
      yield_pa:3.5, depth_m:.0015, damping_s:5.8, wake_gain:2.94,
      drops:[{frame:24,center:[.022,.02],radius_m:.0038,impulse_m_s:-.14,volume_ml:.06}]
    }
  }
})
```

`capillary` also works on `thin_film`. Use XY metres for water, local UV metres for film. `bed` optionally supplies one signed height per cell, X-fastest; `grout` subtracts smooth channels. `driver` names a box whose local Z follows the chart normal. `drops` take increasing one-based steps including preroll; omit `volume_ml` for a pure impulse. Up to 1024² cells per sheet. New `SC01`/`TC01` samples keep the wave state and bed alongside mobile values; `SW01`/`TF01` still decode.

## A gated release

Use one set of **world-space** dimensions and source-frame keys for the visible set and the solver. Add the surrounding wall, lintel, sill and props to the solve. A rendered mesh alone has no collision effect.

This small `ba script` example fills the upstream side of a pair of sliding doors. The lower face of each door meets the closed bottom of the domain. It checks that the room at negative Y stays dry through frame 12.

```js
const colliders = []
function box(id, center, half_extents, keyframes = []) {
  colliders.push({id, shape: {Box: {center, half_extents}}, sticky: true, keyframes})
}
for (const s of [-1, 1]) {
  box('leaf' + s, [s*.20, 0, .40], [.20, .020, .40], [
    {frame: 12, translation: [0, 0, 0]},
    {frame: 35, translation: [s*.42, 0, 0]}
  ])
  box('jamb' + s, [s*.50, 0, .40], [.10, .075, .40])
}
box('lintel', [0, 0, 1], [.60, .075, .20])
return ba.fluid.solve({
  preset: 'arterial_blood', frames: 40, fps: 60,
  domain_min: [-.6, -1, 0], domain_max: [.6, 1, 1.2], resolution: [48, 80, 48],
  max_particles: 100000, colliders,
  emitters: [{
    shape: {Box: {min: [-.45, .086, .04], max: [.45, .80, .76]}},
    initial_velocity: [0, -1.5, 0], particles_per_cell: 3, continuous: false
  }],
  dry_witness: {min: [-.6, -1, 0], max: [.6, 0, 1.2], through: 12},
  receivers: 'auto', // optional: this is the default
  meshing: {surface_scale: 2},
  whitewater: {velocity_threshold: 1.2, crest_threshold: .08, lifetime_s: .8},
  sequence_dir: 'gate', output_object: 'Release'
}).gpu_fluid
```

- Distances are metres. Emitters use box `min`/`max`; collider boxes use **half** extents. Emitter cylinders are along +Y with full `height`; collider cylinders are along Z with `half_height`.
- Keyframes prescribe rigid obstacles in **liquid, gas and coupled** modes: plane, box, sphere, capsule or cylinder. Translation is an absolute offset from the bind pose. Optional `rotation: [x,y,z,w]` is a unit quaternion. Give every member of a rigid assembly the same `pivot` and keys. The default pivot is the shape centre. Use distinct increasing integer frames. Poses hold outside the keys; intervening translations are linear and rotations take the shortest arc. Sample eased Blender motion densely. Do not combine keys with the stationary conveyor boundary's velocity overrides. Gas re-voxelizes animated colliders every substep so their current pose and wall velocity drive the obstacle field and pressure boundary; a keyed object must be analytic. Triangle meshes use a static voxel band, which can be combined with animated analytic primitives.
- Keys apply at the end of each source frame. `fps` advances the simulation; `preroll` adds warm-up steps, and `stride` holds output samples without skipping physics. `start_frame: 0` seeds a reservoir at the start of warm-up. Match playback keys to the same clock; use `stride: 1` through a release.
- Keep the largest domain extent/resolution ratio at or below 25 mm. `allow_coarse: true` (`--allow-coarse`) is a diagnostic preview override. `meshing.surface_scale: 2` (`--surface-scale 2`) allocates sparse 8³ pages at half pitch. This refines the surface, not the pressure grid. A truncated surface fails publication. Size the initial fill at `volume × particles_per_cell / dx³` plus headroom.
## Wet walls and moving props

Set `sticky: true` on **each collider** that should catch blood or water trails. Include the inner side walls, rear wall and doorway returns. With `receivers: "auto"` (the default), each enabled sticky box gets all six faces, including the backs of sliding doors. Planes cover the solve domain and mesh triangles use outward winding. Spheres, capsules and cylinders have local curved charts. Wetting follows the same rigid keys as the surface; triangle meshes use the existing static collision band.

Automatic charts target a common 6.5 mm pitch and coarsen together if needed to fit the memory budget and four-million-texel atlas. `layers.wetting` reports chart and texel counts. An explicit array replaces automatic selection: for example `receivers: [{collider:"leaf-1", face:"+y", resolution:[96,160]}]` selects one box face, even if the collider is non-sticky. Box faces accept `+x`, `-x`, `+y`, `-y`, `+z`, `-z`. Use `receivers: []` to disable the layer. CLI preset solves use `--receivers auto` by default or `--receivers none` to opt out. If you pass a `layers` list, include `wetting` to publish it.

`wetting` records local optical contact and runoff. `thin_film` is a separate planar fluid solver with fractional mass transfer. They share subcell contour reconstruction and a feathered wet mask. Cache playback derives those contours from the stored fields, including V3 grids; it cannot add contact to a face that was never recorded.

## Playback and checks

**`.bfluid` means Baku Fluid.** The binary mesh and particle cache is independent
of the preset: water, beer, espresso, honey, blood and custom mixtures all use it.
The same sequence system exports smoke and fire grids as OpenVDB (`.vdb`).

For lightweight `render.sequence` playback, save the scene next to the take
directory. On an existing mesh with its materials set, use
`D.objects["Pour"]["baku_fluid_sequence_dir"] = "//take"` and
`D.objects["Pour"]["baku_fluid_layer"] = "liquid"`. Grid layers use `"wetting"`,
`"thin_film"` or `"shallow_water"`; use `"spray"` for a droplet proxy or point cloud.
Keep the index and scalar companions together.
To put several solver clocks on one scene timeline, set each affected proxy's
`baku_fluid_frames` string to a JSON array. For example,
`D.objects["Pour"]["baku_fluid_frames"] = JSON.stringify([13,17,21,21,25])`
uses solver frames 13, 17, 21, 21 and 25 on scene frames 1–5. Each entry is
a positive solver frame before the take's stride is applied. Holds and reverse
are allowed. Use the same map for all layers of a take. Supply an entry for
every rendered scene frame, including hidden intervals. Without a map, the
solver frame is the scene frame. This applies to local and farm playback.
For volumes use a Blender Volume with e.g. `//smoke/frame_0001.vdb` and
sequence timing enabled. The farm bundles the requested samples. Each lane
binds temporary data for one frame and restores the scene afterward. Use
`import_sequence` instead when the saved file needs standalone Blender playback.

`sequence.json` indexes the liquid mesh (`frame_####.bfluid`), every live secondary (`spray_####.bfluid`) and enabled compressed grids (`*.ba_mseq`). The point track carries radius, velocity, kind, slot, lifetime and age. A slot persists while the drop lives and can be reused after retirement. The reader also exposes legacy embedded secondaries.

`ba.fluid.import_sequence({sequence_dir:'gate', output_object:'Replay'})` creates ordinary keyed Blender objects, shared droplet instances and Cycles materials. `materials:{liquid:'MyGlass',spray:'MyDrops'}` selects existing materials per layer. Set `auto_material:false` for an unshaded inspection. For a single sample, use `ba.fluid.load_sequence_frame({sequence_dir:'gate',object:'Points',layer:'spray',frame:30})`.

Check `dry_witness` (substep centres and sampled mesh vertices), `mesh.max_abs_change_percent` (signed enclosed volume relative to the first nonempty mesh), and `liquid` (speed, primary speed limits, CFL-limited frames, oldest spray, samples, rejected birth requests). Inflow, drains and transfer to mobile film change the physical bulk volume. Inspect every opening frame with `scene.overlaps` using the **visible** fluid object, the evaluated door/wall/prop meshes, `include_children:true`, `exact:true` and `frame`. Inspect impact and retreat too. Moving an extracted mesh or adding a smoothing modifier invalidates its measured clearance.

Run the full-scale acceptance fixtures in release on a real GPU:

```sh
cargo test --locked --release -p ba-fluid-gpu --test v3 -- --include-ignored --test-threads=1 --nocapture
cargo test --locked --manifest-path tear/Cargo.toml --test mbt_fluid_gpu --test pbt_fluid_gpu
cargo test --locked -p ba-daemon --test fluid_sequence -- --ignored --test-threads=1
```
