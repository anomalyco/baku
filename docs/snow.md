# Dry snow, fragments and actor sampling

## Material points and air

A dry contact uses the fraction of damaged bonds on each grid node.
A compressed stationary contact retains the original friction law.
As a patch opens, the ratio of gathered mass to the eight-point reference
mass controls the remaining tensile strength and dilation. A damaged grain
only supports reconstruction samples inside its reduced support radius.
Liquid-coupled solves keep the wet stress and surface reconstruction paths.

With powder enabled, one source point can transfer whole 1/1023 fill
increments to the air. Fine grains follow nearby moving solids through drag.
A released fragment inherits its donor velocity and material and tumbles independently.
Its visible radius comes from the ice volume, while drag and contact use
the porous envelope. Fine grains and fragments use
the high byte of the seed for the material index. A landing is damaged,
uncompacted snow. Returns smaller than a fifth of a point can share a new
point within a half-cell and material on the same frame. Colliding hash
keys fall back to separate points. The scene bounds remain open to outflow.
Snowfall has a separate material and statistical accumulation rate.

Vertex coverage and rest-space cling samples describe the appearance of a
coating. They do not add mass to the solver. In dry contact, local supply
limits coverage and acceleration removes it. Liquid-bearing points and
stains remain in the coupled solver.

## Sampling deforming colliders

For native extensions supporting concurrent independent instances, set
`BAKU_ACTOR_EVAL_WORKERS` on the daemon before opening a session. The default
is one. The host partitions missing poses into contiguous ranges, instantiates
one private workspace per range, and publishes results in order through
the usual actor cache. Other parts using the same poses share the results.

Each workspace can load a complete copy of the rig. Choose a worker count
that fits host memory and benchmark it on the actual scene. Leave the
variable unset for extensions with singleton state, sequential playback
dependencies or unknown support for simultaneous instances.

To compare exact native mesh positions and time cold and cached sampling,
point `BA_EXTENSIONS_DIR` at a trusted installation, set `BAKU_TEST_ACTOR`
to its evaluator ID and set the worker count above one. Run:

```sh
cargo test --locked --release -p ba-ffi --lib snow_collider_track_matches_serial_native_poses -- --ignored --nocapture
```
