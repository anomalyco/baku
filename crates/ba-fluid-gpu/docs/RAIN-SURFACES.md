# Wet receivers for rain

`ba guide` has a small working example. Use **puddle** when the art direction
requires a fixed footprint, **shallow_water** for a moving shoreline,
**surface_drops** for individual lenses, and **thin_film** for a continuous
liquid layer. Each pair is exclusive. The field, cache and camera are shared.

```js
await ba.fluid.solve({
  scenario: "rain", frames: 24, playback: "keyed",
  output_object: "OrbitRain", sequence_dir: "storm",
  rain: {
    preset: "heavy_downpour",
    puddle: {
      preset: "asphalt_puddle", center: [1.85,-2.1], radius: [1.68,1.46],
      road_z: 0, depth_mm: 6, shape_noise: 0.114, wet_rim_m: 0.085,
      resolution: 320, preroll_frames: 32, loop_frames: 24
    },
    surface_drops: {
      preset: "glass_rain", origin: [-0.78,3.998,0.38],
      width_m: 3.44, height_m: 2.46, count: 4000, sliding: 500
    }
  }
});
```

`ba fluid solve --scene rain --frames 24 --rain '{"show_streaks":false,"puddle":{},"surface_drops":{}}' --out-dir ./storm`
takes the inner `rain` object. Use a fresh output directory. `show_streaks:false`
keeps the impacts. Seek `puddle` (alias of `shallow_water`) or `surface_drops`
with `ba.fluid.load_sequence_frame`. A host loading beads needs a GPU for
tessellation. RN02 stores 64 bytes per bead slot rather than storing millions
of mesh vertices; RN01 takes still load with their original digests.

## What happened in ORBIT

The old ellipse multiplied the initial fill, not the solution. A 6 mm layer
whose head was 4 mm above the road had a bed at −2 mm. As it spread, shallow
parts and capillary troughs disappeared under the plane even as volume rose
from 42.19 to 42.51 L. No warmup made the first frame unusually flat. In a
48-frame replay of that shot the visible area went from 7.19918 m² to a peak
of 7.60821 at frame 15 and down to 6.96319 at frame 48. The animation also
jumped back to its starting state on repeat.

The pinned receiver starts at hydrostatic equilibrium. Its authored bed has an
irregular bank and a signed distance through the outer collar. An implicit
overflow drain keeps the resting columns fixed. Rain applies equal/opposite
local cavity and rim impulses to the original capillary integrator. A smooth
weight at the bank, a deterministic GPU reduction and a bounded zero-mean
displacement keep the road visible outside the pool. Only waves perturb the
optical normals. A second prewarmed wave front is optional: equal-power mixing
and a GPU checkpoint close the wave cycle without resetting the window or
airborne rain. The period applies to the puddle alone. `loop_frames:0` disables
looping. A decorative wet collar is not part of the standing-water area.

The original 3.44 × 2.46 m window had 192 × 144 film samples: a sample spanned
17.92 × 17.08 mm. Smoothed contours could not recover the shape of a sub-mm
bead. A broad area light across the extruded wet patch produced beige shapes.
The new receiver stores moving caps instead of using that grid as geometry.

## Controls and scope

- Puddles: `asphalt_puddle`, `cobblestone_puddle`, `blood_pool`. Set `road_z`
  to the real flat supporting plane. `radius` is XY semi-axes in metres.
  A pinned bed models an already full basin, not flooding or erosion.
- Drops: `glass_rain`, `heavy_windshield`, `condensation_mist`, `blood_on_glass`,
  `oil_beads`. `count` includes `sliding`. Footprint radii `min_mm` and
  `max_mm` are millimetres, not airborne diameters. Mobile heads leave the
  finite chart at its edges; mergers and satellite release transfer rather
  than generate volume. The population can decrease. Swept contacts use a
  spatial hash and reciprocal integer votes. A finite-capacity receiver
  routes extra impacts to existing liquid when there are no vacant slots.
- The capillary retention scale is πaγ(cos θᵣ − cos θₐ). Surface variation,
  wet friction and viscosity modulate release. A wet wake keeps its own
  volume, bend and clearing width. Long wakes can progressively shed satellites.
  The mass of two merging heads is summed immediately. The new cap relaxes
  its pinned footprint on a capillary-inertial and viscous clock. The blood
  preset models viscous, pigmented liquid, not biological clot chemistry.
  This is a reduced contact-line model, not a full free-surface flow solve.
- Chart origin is bottom left in metres. Unit tangents U and V default to
  +X and +Z, front −Y. `curvature` is signed radians about V. For a static
  arbitrary mesh, supply `chart:{resolution:[nx,ny],points:[...]}` with the
  regular UV lattice sampled in world space, U fastest (at most 65 × 65).
  The contact BVH and local tangent metric share the 00→11 diagonal.
  Keep the receiver inside the rain bounds. There is no scene-mesh auto-scan.
- Use a small patch and `subdivisions:48` at 10 cm. The GPU inverts the cap
  volume, computes curved positions and normals and separates front/back
  contact normals. This removes the film grid from the droplet silhouette.
  It does not imply infinite tessellation. For wide shots use 12–16 segments.
  Opt into a condensation veil with `mist` between 0 and 1. Its clearing mask
  is deliberately separate from the cap geometry. A volume-preserving warp
  moves the apex downhill and broadens the leading shoulder. The inverse
  transpose of the warp supplies the optical normal. The front face carries
  `rain_path_m`: normal thickness for Beer–Lambert extinction. Blood uses
  the #354 arterial spectrum with 8× the bulk extinction coefficients for
  thin caps. The shader does not trace a volumetric random walk.
- For a refractive glass contact use `glass_contact:true` (index ratio at
  the rear face); use false for an air-backed optical test. For focused
  Cycles shadows set `caustic_light` and `caustic_receiver` to the light
  object and diffuse backing object names. Layout matters: the proof uses
  millimetre scene units, a small disk key and a backing 3.55 mm below the
  drops. Authored geometry coordinates are metres; the study parents the
  mesh to its SI-to-scene transform. The off/on pair changes only the key’s
  shadow-caustics flag. There is no emissive dot or painted shadow.

## Measurement protocol

`BA_RAIN_TIMINGS=1 cargo run --locked -p ba-fluid-gpu --example surface_rain`
measures a 3.44 × 2.46 m pane with 28,000 seeded slots, including 3,000
initial sliders, no additional impacts. Five warmup frames, 48 timed steps.
GPU milliseconds use pass timestamps for motion, contact and settlement.
M slots/s is **capacity** divided by device time, not collision count or
end-to-end throughput. Readback and host publication are separate.

`cargo run --locked -p ba-fluid-gpu --example surface_rain -- ./storm`
reports projected upward triangle area, clipped against road Z and excluding
the collar, plus wave RMS. Use the same receiver recipe and 48 frames with
looping off to measure drift independently of the repeating shot. Peak-to-peak
drift relative to the initial area: **8.960% → 0.000%**. The new area is
7.71587 m² every frame, with nonzero waves on frame 1.

The one-frame bridge take uses 100,000 precipitation streams with airborne
geometry hidden, 28,000 slots, 12 subdivisions and no preroll. Upload includes
GPU mesh generation and native Blender publication. Cycles: ORBIT, 1080p,
16 samples, one warmup per state then five alternating wet/dry pairs. Times
are medians of `render_ms`, not elapsed wall. The machines were shared.

|Device|Pass|GPU ms|M slots/s|Upload ms|Dry ms|Wet ms|Δ Cycles|
|---|---:|---:|---:|---:|---:|---:|---:|
|RTX 5090|1|0.00271|10347.4|348.6|4869.99|4888.95|+0.39%|
|RTX 5090|2|0.00377|7434.9|446.3|1797.11|2447.93|+36.21%|
|RTX 5090|3|0.00365|7662.8|199.0|1104.54|1072.05|-2.94%|
|M5 Max|1|0.11145|251.2|239.2|2143.11|2222.53|+3.71%|
|M5 Max|2|0.19130|146.4|329.2|2711.43|2823.63|+4.14%|
|M5 Max|3|0.15956|175.5|449.8|2136.14|2372.64|+11.07%|

1. First integrated solver and optical bridge.
2. Fast path for stationary micro-beads; revised pinning and shadow closures.
3. Row-major bins for analytic charts, bypassed camera scans on priming
   frames, and reduced wide-shot tessellation (1,468,710 → 1,042,840 triangles).

These are snapshots of the three passes. Neither a negative Cycles delta nor
a smaller mesh guarantees a speedup; publication time includes host and
Blender work. Material and phase corrections followed the measurements.
The final 48-step device recheck averaged 0.00377 ms on Vulkan and 0.20054 ms
on Metal (p95 0.00429 / 0.57662 ms). The measured loop including a blocking
timestamp read each step averaged 0.259 / 0.625 ms. These are not timings
for a whole scene or hard upper bounds. Two independent guide-only trials
published both receivers in a single command, with 0% drift over four frames
on both devices and an active wave field on the first frame.

### Research

Three rounds of 25 specialists considered the original shot, surface
physics, dielectric rendering and implementation cost. Useful starting points:

* [Kaneda et al. — Animation of Water Droplet Flow on Curved Surfaces](https://home.hiroshima-u.ac.jp/kin/publications/PG96/droplet.html)
* [Wang, Mucha & Turk — Water Drops on Surfaces, SIGGRAPH 2005](https://doi.org/10.1145/1073204.1073284)
* [Cycles — selective shadow caustics with manifold next event estimation](https://projects.blender.org/blender/blender/commit/1fb0247497b27632f2a15b5ce803336e6e495255)

## Thermal glass and moving receivers

For a car travelling along +Y, run the shot in the vehicle frame. Place the
camera behind the screen, looking along +Y. Here U points toward the driver's
left, V up and back. Their cross product points into the rain. The field,
receiver geometry and camera are all in the same frame. Animate the street
past the camera. Changing the camera alone never accelerates a bead.

```js
await ba.fluid.solve({
  scenario:"rain", frames:48, playback:"keyed", output_object:"Screen",
  rain:{
    preset:"heavy_downpour", wind:[2,0], drops:40000,
    domain_min:[-6,-8,0], domain_max:[6,8,4],
    surface_drops:{
      preset:"heavy_windshield", origin:[0.8,1.1,0.86],
      tangent_u:[-1,0,0], tangent_v:[0,-0.6,0.8],
      width_m:1.6, height_m:0.86, curvature:0.12,
      count:2400, sliding:160, subdivisions:16, mist:0.44, preroll_frames:0,
      weather:{
        surface_velocity:[0,17,0], surface_acceleration:[0,0,0], wind_z:0,
        air_c:22, glass_c:16, humidity:0.85, edge_cooling_c:3,
        refog_time_s:1.25, dry_time_s:4, condensation:3500,
        resolution:[512,320], impact_transfer:0.08,
        wiper:{pivot_m:[0.2,-0.04], radius_m:[0.09,1.18],
               angles_deg:[2,105], start_s:0.42, duration_s:0.64}
      }
    }
  }
});
```

For a long take, prefer baking to a sequence and loading the desired
`surface_drops` frame. `keyed` publishes a separate mesh for each exposure.
RN03 stores the clear and wet fractions, condensation sites, and regular bead
slots under the same frame checksum. Seeking never needs to infer the last
pass of a blade from the current positions. Omitting `weather` selects the
original RN01/RN02 paths, including the old preset defaults.

- `weather` enables the wet receiver. Set `substrate` to `glass` (default),
  `metal`, `paint` or `porous`. For solids use `albedo` (linear RGB).
  The generated chart **is** the receiving material; avoid a second coplanar
  surface. The graph reads point fields `rain_clear` and `rain_wet`. It
  does not modify unrelated objects or their shared materials.
- `mist` on `surface_drops` controls maximum haze. `humidity` is a fraction,
  not a percentage. The Magnus dew point and the local glass temperature
  determine where water can condense; `edge_cooling_c` adds edge cooling.
  `condensation` is the number of seeded optical sites (0–100,000), separate
  from active sliding slots. These represent vapour exchange, **not** another
  source of liquid mass for the contact solver. The reduced growth model
  does not solve vapour diffusion between individual nuclei. With optical
  sites enabled and more than 16 regular slots, a quarter of the initially
  stationary slots are reserved for impacts. `sliding` is always seeded.
- `resolution` counts **vertices** in U and V, 16–1024 each. For a sampled
  chart, subdivide each chart interval equally. For example, a 5×3 chart
  accepts 513×257. The mask follows the actual swept segment each step; a
  departing, merged or shed head leaves its previous marks behind.
  `refog_time_s` and `dry_time_s` are separate exponential time constants.
  Neither fraction counts as mass. Only the head and retained trail do.
  Use a small receiver patch at macro scale: for 6×4 cm, try 768×512,
  64–128 active slots, `subdivisions:48` and 300–800 nucleation sites.
  Finite sampling still matters; increase detail for a tighter crop.
- `pixel_size_m` defaults to zero: build individual curved lenses. For a
  wide shot, set it to the **smallest** projected pixel width on the pane
  over the entire shot. For example, `0.0004` integrates sites smaller
  than 0.4 mm in diameter into the film's optical coverage. The threshold
  never depends on the last camera position or frame visited. Simulation
  and cache still retain every site. The optical mesh budget is six million
  vertices; dense populations automatically reduce the microcap side count.
- Wind is in m/s. Add `wind_z` for the vertical component of surface drag.
  The receiver's prescribed world `surface_velocity` and `surface_acceleration`
  set relative airspeed and inertial load. A tilted windshield projects
  headwind uphill; reducing its speed restores gravity-driven flow.
  `impact_transfer` controls the fraction of tangential incident momentum
  retained by the liquid. Normal reaction and unretained momentum go to the
  solid. Crown streaks represent airborne spray; receiver satellites are
  accounted for by debit from the incident liquid. Horizontal vehicle
  velocity also offsets the flight tile; vertical vehicle velocity affects
  the contact impulse and surface flow, not airborne flight lifetimes.
- A wiper stroke follows a smooth start/stop arc about `pivot_m` between inner
  and outer `radius_m`, in chart metres. `angles_deg` run counter-clockwise
  from +U; swap endpoints to reverse. `start_s` includes pre-roll (the
  larger of the two receiver pre-rolls). A separate visible blade can use
  the same smoothstep interpolation. A swept drop joins the leading ridge;
  new impacts can land behind it during the same exposure.

### Physical basis and measurement

The retention scale follows the contact-angle balance in
[Furmidge (1962)](https://doi.org/10.1016/0095-8522(62)90011-9) with a
semicircular contact line. [Breath figures](https://doi.org/10.1103/PhysRevLett.57.1433)
motivate the distribution of nucleation sizes. The normal Weber number and
the filament breakup length are reduced models; see
[Yarin (2006)](https://doi.org/10.1146/annurev.fluid.38.050304.092144) and
[Eggers & Villermaux (2008)](https://doi.org/10.1088/0034-4885/71/3/036601).
Surface gain, momentum transfer, drying time and optical strength remain
shot controls, not universal constants.

`BA_RAIN_TIMINGS=1 cargo run --locked -p ba-fluid-gpu --example rain_weather`
measures 48 exposures after five warm-ups. Each starts with 5,000 movers,
2,000 changing incident contact/velocity pairs, and 100,000 optical sites.
The fixture restores the same initial population before timing to avoid
measuring fewer drops after each merge. Wall time includes submission and
device completion. The GPU timestamps cover the solver dispatches, excluding
fixture upload, readback, tessellation, Blender and rendering. This isolates
the receiving surface; the live flight solver is exercised separately by the
end-to-end rain bake.

The default fixture starts with a clean atlas and no blade. Append `-- --wet`
for a separate stress sample: first advance one unmeasured step with the
previous impact buffer, then time recovery, the moving wiper, active heads,
fresh impacts, trace placement and regrowth together. Merges and new births
change the number of active heads in the warm step.
