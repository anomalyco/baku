# Precipitation · design record

Three rounds of 25 reviews (physics, VFX, GPU, Cycles and authoring), followed
by an independent architecture review, converged on four boundaries:

1. **PrecipitationField** samples stratified drop streams at an absolute shutter
   time. The seed and stream ID fix the drop size; the flight number changes
   the launch position. Wind, shear and curl are sampled per flight. The
   artist's drop budget sets sampling density independently of the storm rate.
   A small static heightfield is described by overlapping, axis-aligned roof
   rectangles in XY (world Z up). A plane patch can intercept wind-driven rain.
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
