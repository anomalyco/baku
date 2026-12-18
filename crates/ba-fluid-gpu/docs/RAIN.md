# Precipitation · design record

For fixed shorelines, individual refractive drops, curved panels and
shadow caustics, see [Wet receivers for rain](RAIN-SURFACES.md). The
original recipes below are for freely moving sheets.

Three rounds of 25 reviews (physics, VFX, GPU, Cycles and authoring), followed
by an independent architecture review, converged on four boundaries:

1. **PrecipitationField** samples stratified drop streams at an absolute shutter
   time. The seed and stream ID fix the drop size; the flight number changes
   the launch position. The low word of a fixed-point clock preserves phase
   up to frame 1,048,574. Intervals crossing the floor include the next birth.
   Wind, shear and curl are sampled per flight. The
   artist's drop budget sets sampling density independently of the storm rate.
   A small static heightfield is described by overlapping, axis-aligned roof
   rectangles in XY (world Z up). A plane patch can intercept wind-driven rain.
   Heights sample wrapped XY positions. Wall interception walks crossed tiles;
   film configurations must fit a conservative 64-tile traversal bound.
   The visibility mask affects the camera stream only.
2. **Impact events** come from the same trajectories as the visible streaks.
   Count each surface crossing once, even across the volume's wrap seam.
   Integer accumulation allows concurrent hits without float atomics. A separate
   dispatch resolves them into the capillary sheet's existing depth and impulse
   buffer. The original shallow-water CFL clock and thin-film integration stay
   authoritative. No 3D liquid domain and no host list of impacts.
3. **Rain optics** translates the compact exposure samples into Blender meshes.
   Shutter time is angle / (360 × fps). The geometry already spans that interval;
   blurring it a second time would double the streak length. Keep material
   choices and ray visibility out of the physical solver.
4. **Presets** resolve once before device creation. Cache the resolved shot,
   including camera, seed, domain and receiver settings. Seeking a cache reads
   one sample. A cold simulation seek replays the stateful receivers from their
   initial condition; a field without receivers can skip directly to a frame.

## Research notes

- [Marshall–Palmer and measured spectra](https://hess.copernicus.org/articles/20/193/2016/):
  sample a truncated exponential with slope 4.1 R^-0.21 per mm, 0.5–5 mm.
- [Atlas, Srivastava & Sekhon](https://doi.org/10.1029/RG011i001p00001):
  terminal speed 9.65 − 10.3 exp(−0.6 D) m/s for D in mm. No additional
  free-fall acceleration after terminal speed.
- [Garg & Nayar](https://cave.cs.columbia.edu/repository/Rain): backlighting,
  viewing angle and oscillation vary brightness within and between exposures.
  The ribbon is an approximation, not a measured streak texture.
- Stable stream order is required for same-device seek identity. Compare
  different shader backends with tolerances for transcendental functions.

## Authoring

```sh
ba fluid presets
ba fluid solve --scene rain --preset heavy_downpour --particles 100000 \
  --frames 24 --out-dir /tmp/court-rain \
  --rain '{"wind":[1,3],"canopies":[{"min":[-5,0],"max":[-1,4],"height":3.48}]}'
```

In a Psychoscript run, import that take with
`ba.fluid.import_sequence({sequence_dir:"/tmp/court-rain"})`, or author the
receivers and bake together:

```js
const rain = {
  preset: "heavy_downpour", seed: 42, fps: 24,
  camera: {origin: [1.29,-8,1.366], forward: [-0.141,0.99,-0.013],
           near: 0.45, fade_m: 2, fov_y_deg: 39.78},
  canopies: [{min: [-5,0], max: [-1,4], height: 3.48}],
  shallow_water: {
    origin_xy: [0,-4], size_xy: [4,4], resolution: [256,256],
    surface_z: 0.004, base_depth_m: 0.006, substeps_per_frame: 3,
    capillary: {pool: {center: [1.85,-2.1], radii: [1.68,1.46]},
                depth_m: 0.006, damping_s: 1.75}
  },
  thin_film: {origin: [-0.78,3.998,0.38], tangent_u: [1,0,0], tangent_v: [0,0,1],
              width_m: 3.44, height_m: 2.46, resolution: [192,144]}
};
const shot = await ba.fluid.solve({rain, frames: 24, sequence_dir:"orbit-take",
                                   playback:"keyed", output_object:"OrbitRain"});
```

The same object goes under `gpu_fluid.rain` in `bake.physics` with `kind:"FLUID"`
and `solver:"GPU"`. Use a new or empty output directory. `playback:"none"`
writes a take without Blender geometry. `last` publishes a single exposure;
`keyed` creates one frame mesh per nonempty layer with native visibility keys.
For long shots, cache once and load a sample with
`ba.fluid.load_sequence_frame({sequence_dir:"orbit-take", layer:"rain", frame:12, object:"Sample"})`.
Keep the field and camera fixed during a take. Omitting `camera` disables frustum
clipping and uses a +Y view for the ribbon orientation.

Presets: `light_drizzle`, `steady_rain`, `heavy_downpour`, `wind_storm`,
`neon_noir`, `blood_rain`, `freezing_sleet`, `tropical_monsoon`. `custom`
starts from steady rain. Override rate, diameter range, tilt, gust, shutter angle,
optics or receiver properties; read the resolved controls in `rain_presets`.
All distances except `min_mm` and `max_mm` are metres. Wind is horizontal m/s.
Use the field as the sole impact source on a receiver; standalone scene drivers,
drops and capillary rain are rejected rather than doubled.

### Boundaries

The camera stream is a budgeted sampling of rainfall. Each stream has five
output lanes. A second birth in one exposure can reuse the mist lane. Both
impacts still feed the receivers. The rate calibrates the
expected volume of an unobstructed collector, not a guarantee of exact volume
in every frame. One cell receives at most 2 mm depth and 0.24 m/s wave kick per
step. Splash and mist are exposure-only secondary samples. Roof proxies and a
one-sided planar film catchment are authored in world space; the solver does
not infer animated colliders from arbitrary Blender meshes. The shallow-water
solver retains its adaptive 20-byte CFL clock readback. Only requested exports
read full sheet data and compacted render records.

## Performance runs

`BA_RAIN_TIMINGS=1 cargo run --locked -p ba-fluid-gpu --example rain` on
RTX 5090 Vulkan and M5 Max Metal. Mean of 48 exports after one warmup.
100,000 stream slots, 2 mm calibration diameter, ten-frame transit,
512² puddle and a horizontal roof. ~10,001 hits/frame; ~93,375 visible primaries
plus ~39,970 secondary exposures after shutter and roof rejection. The timer
sums three precipitation pass pairs plus the initial shallow-water dispatch
batch and capillary wave pass. Wall includes the CFL sync, transfers, export
and counting. The indirect cost of canopy intersection is part of the emitter;
it is **not** an independently timed pass.

|Device / pass|GPU ms|Stage 1 / 2 / 3 ms|Bulk + waves ms|Wall ms|M streams/s|Upload ms|Dry / rain Cycles ms|Delta|
|--|--:|--:|--:|--:|--:|--:|--:|--:|
|RTX 5090 / 1|0.0774|0.0011 / 0.0058 / 0.0030|0.0675|12.665|7.90|173.21|2487.74 / 3112.91|+25.13%|
|RTX 5090 / 2|0.0829|0.0012 / 0.0015 / 0.0066|0.0735|10.271|9.74|145.75|2865.78 / 3127.73|+9.14%|
|RTX 5090 / 3|0.0779|0.0011 / 0.0010 / 0.0049|0.0708|8.528|11.73|59.48|1444.64 / 1458.73|+0.98%|
|M5 Max / 1|0.5595|0.0175 / 0.0748 / 0.0272|0.4400|6.262|15.97|103.80|2460.34 / 2591.72|+5.34%|
|M5 Max / 2|0.4279|0.0299 / 0.0146 / 0.0519|0.3315|4.214|23.73|86.13|3103.6 / 3804.41|+22.58%|
|M5 Max / 3|0.6888|0.0495 / 0.0319 / 0.0764|0.5309|4.902|20.40|30.95|4232.88 / 4633.94|+9.47%|

1. `bee07fc` — prepare / expose + hit / resolve; full five-lane readback.
2. `227b52f` — fused sampling + expose + hit / block prefix / scatter + resolve.
   Export wall speedup vs 1: **1.23×** on Vulkan, **1.49×** on Metal. GPU-only time increased on Vulkan.
3. `db3d621` — same dispatch; two-triangle ribbons and indexed fully wet grid.
   Combined triangles fell from 1,712,194 to 729,796. GPU variance between
   passes 2 and 3 is not a compute improvement.

**Bridge measurement:** a separate one-frame heavy-downpour take, 100,000
streams, 103,777 emitted records including splashes, 512² receiver, no frustum
rejection. Upload is Blender publication wall including geometry generation
but excluding cache decode. 1920×1080 Cycles, 16 spp, one warmup per state then
five alternating pairs with the keyed collection hidden/visible. Ratio of
median render times, not total solve-to-image latency. Both machines were
shared: timings vary considerably, so these observations do not establish a
portable upper bound. Gallery images have camera culling and a different
receiver layout.

### Post-audit verification

After the three passes, `79e99ad` fixed lost births across wrap boundaries,
tile-edge receiver hits, long-shot clock precision, world-Z secondary gravity
and near-plane fade. A late-frame regression checks all 256 altitude bins at
frame 1,048,574 and measures a ceiling collector, an upwind film, and a roof at
the top boundary. An independent slab-intersection check on 48 wind-storm
frames found **0 of 4,640,220 primary segments** intersecting the sheltered
column (10 μm tolerance; secondary spray excluded).

This changes the workload: the calibration storm now produces 103,375 primary
exposures and 34,543 secondary samples per frame, on average. A five-pair
validation with 105,340 records and 732,922 triangles in the render take
measured the following. Dry times ranged from 2.55–5.20 s on Linux and
5.46–11.20 s on macOS. The RTX run exceeded the 20% target; the small negative
Metal delta is noise, not a speedup.

|Adapter|GPU ms|Wall ms|Upload ms|Dry / rain ms|Delta|
|---|---:|---:|---:|---:|---:|
|RTX 5090|0.0850|16.796|74.15|4507.38 / 5670.74|+25.81%|
|M5 Max|0.8776|5.937|53.08|7826.51 / 7790.51|−0.46%|

### Seek validation

On one device, the tests compare all falling and secondary records and both
receiver planes for exact equality across continuous playback, cold seeks,
rewinds and disk loads. This contract is for simulation and cache data.
Two fresh OptiX processes rendering the same keyed take in ORBIT did not give
byte-identical RGB. At 1080p, fixed 8 spp, seed 10, adaptive sampling, dither
and denoising disabled, warm 1→2→3 vs cold 3 differed in 174 of 6,220,800
8-bit channels (mean absolute difference 0.000109, maximum 80). With ordinary
16-sample denoising the mean was 0.0201. Do not rely on final Cycles PNG hashes
to verify a cache seek.

### Longer paired check

Because the five-pair recheck was noisy, both hosts repeated the same render
protocol with 11 alternating pairs after warmup. The median of the **within-pair**
rain/dry changes was **+1.39% OptiX** and **+1.35% Metal**. The ratios of
the two independent medians were −0.75% (1148.46 / 1139.81 ms dry / wet)
and −0.37% (4772.91 / 4755.04 ms). Individual pair deltas ranged from
−10.89 to +43.49% and −62.86 to +48.86%, respectively. These measurements
are too variable to certify a universal 20% bound.
