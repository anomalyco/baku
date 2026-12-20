# Standalone production renders

Use the package from `tools/build-cycles-worker.sh` (or `.ps1`). The
authoring engine is only used by the independent oracle in Tear.

## Lightmaps

```sh
ba-cycles-worker --scene scene.bsg --arena scene.bin --device OPTIX \
  --bake-object 1142534733420102030405060708090a --bake-type COMBINED \
  --bake-margin 8 --out-exr lightmap.exr --out-png lightmap.png
```

Use the lowercase hex **entity** ID, not the shared mesh ID. The mesh's
per-corner UV stream is the active map. Use the render dimensions for the
atlas, zero shutter, and `COMBINED`, `DIFFUSE`, `EMIT`, `AO` or `NORMAL`
(world-space, encoded to [0,1]). Margin defaults to zero. Output is raw
scene-linear float EXR and/or linear 16-bit PNG. If no UV triangle covers
a texel center the bake fails before writing either file, even when a
conservative edge or margin would have touched pixels.

For `--serve stdio`, use the [live protocol](LIVE.md) with this control line:

```json
{"command":"bake","revision":1,"bsg_path":"scene.bsg","arena_path":"scene.bin","width":512,"height":512,"bake_object":"1142534733420102030405060708090a","bake_type":"COMBINED","bake_margin":8,"out_exr":"lightmap.exr","out_png":"lightmap.png"}
```

The reply contains `revision` and `texels`. Each bake uses an isolated
session so its pass layout cannot interfere with progressive rendering.

## AOVs (multi-pass EXR)

One-shot renders accept a comma-separated `--aovs` subset of the ten exact
lowercase names below:

```sh
ba-cycles-worker --scene scene.bsg --arena scene.bin --device CPU \
  --out-exr passes.exr \
  --aovs beauty,alpha,normal,depth,albedo,emission,diffuse_direct,glossy_direct,transmittance,holdout
```

Without `--aovs`, behavior and the RGBA float EXR/PNG outputs are unchanged;
only the Combined pass is created. With `--aovs`, the EXR is scene-linear
float32 with named channels in a layer-per-pass convention:

| AOV | EXR channels | Cycles source and semantics |
|---|---|---|
| `beauty` | `beauty.R`, `beauty.G`, `beauty.B`, `beauty.A` | Combined pass, RGBA |
| `alpha` | `alpha` | Combined alpha (coverage), clamped to 0..1 |
| `normal` | `normal.R`, `normal.G`, `normal.B` (XYZ) | Native Normal data pass, components clamped to -1..1 |
| `depth` | `depth` | Native Depth pass, clamped to 0..65504 for HALF readers (sky defaults to 65504; `--depth-bg` overrides sky within this range) |
| `albedo` | `albedo.R`, `albedo.G`, `albedo.B` | Native Diffuse Color pass |
| `emission` | `emission.R`, `emission.G`, `emission.B` | Native Emission pass (surface/volume emission, not world background) |
| `diffuse_direct` | `diffuse_direct.R`, `diffuse_direct.G`, `diffuse_direct.B` | Native Diffuse Direct pass |
| `glossy_direct` | `glossy_direct.R`, `glossy_direct.G`, `glossy_direct.B` | Native Glossy Direct pass |
| `transmittance` | `transmittance` | Scalar 0..1, `1 - alpha` (native accumulated transparency) |
| `holdout` | `holdout` | Scalar 0..1, `1 - alpha` (holdout coverage against the opaque world) |

The default film is opaque, matching the ordinary worker and the reference
render. Add `--transparent-film` to an AOV render for foreground coverage:
empty sky has alpha 0 and transmittance 1, and the beauty pass has transparent
background. Without a holdout object, `holdout` stays zero even on empty sky.
The two options are mutually exclusive: Combined transparency alone cannot
disambiguate an object matte from transparent sky.

Use `--holdout-object ID` with `--aovs beauty,alpha,holdout` to mark an
instance as a Cycles holdout. ID is the lowercase hex entity ID (as in
`--bake-object`). The worker uses an opaque world, so holdout holes are
the source of film transparency; `transmittance` and `holdout` coincide
for this configuration. This is film transmittance, not a spectral
transmission or absorption coefficient.

Request order selects the requested passes but OpenEXR/OIIO may order channels
in the file, so consumers must read channels by name. Empty, duplicate or
unknown names fail before rendering. Only the requested Cycles passes are
added; channels share the Combined buffer and no extra render passes are
created for absent AOVs.

RGB channels are non-negative and clamped to finite float range. Missing or
non-finite samples are clamped into their documented bounds, so every written
channel is finite. `--aovs` requires a one-shot `--out-exr` render and is
rejected for `--serve stdio`, bakes, and `--validate` (one-shot device leases
are accepted). With `--aovs`, `--out-png` requires `beauty` and uses the same
beauty RGBA for the display PNG.

## Geometry

`Entity.motion` and `MeshRecord.deform` use the existing BSG1 kind 12
record. Mode 1 contains affine 3×4 transforms; mode 2 references a packed
list of position-stream hashes, one float3 per vertex per step. Times are
seconds, strictly increasing, with an explicit zero. The render shutter
is in frames: `[0,0]` still, `[0,d]` start, `[-d,0]` end or `[-d/2,d/2]`
center. Samples must span the shutter. Cycles 5.3 stores the off-center
positions on `ATTR_STD_POSITION` and uses the native bake integrator.

The Rust v1 writer emits only triangles. Standalone producers may supply
these worker-specific kind-4 subtypes in the geometry directory. Integers
and floats are little-endian; H is a verified 32-byte slab digest, Id is
16 bytes and text is u32 length + UTF-8 bytes.

* **Hair**: `2:u32, shape:u32, keys:u32, strands:u32, P:H, radius:H,
  offsets:H, material:Id`. Raw float3 positions and f32 radii are per key.
  Raw u32 offsets run from zero to `keys` and have length `strands+1`.
  Shape is uniform across the scene: 0 ribbon, 1 thick.
* **Volume**: `3:u32, file:H, density:text, velocity:text, scale:f32,
  color:f32×3`. `file` is a raw u8 slab with the VDB file contents, never
  a path. Supply a float density grid and, optionally, a float3 velocity
  grid in units per second (empty name omits it). Color and density scale
  feed a Principled Volume shader.

## Device leases

For a trusted local producer, pass inherited descriptors separately from
the hashed BSG1 snapshot. Use the existing `ba-fluid-gpu` packed layout:
local float3 positions, uint3 triangles, then an oct16 packed normal (u32)
per vertex. The snapshot supplies matching counts, per-face material and
smooth flags, and conservative bounds. Use a static mesh and keep the
export immutable until release. All instances share the leased geometry.

```sh
ba-cycles-worker --scene scene.bsg --arena scene.bin --device OPTIX \
  --lease-object 1142534733420102030405060708090a \
  --lease '{"memory_fd":5,"semaphore_fd":6,"uuid":"0123456789abcdef0123456789abcdef","bytes":256,"vertices":4,"triangles":2,"value":1}' \
  --out-exr frame.exr
```

On Linux use Vulkan OPAQUE_FD memory and timeline semaphore handles,
physical device UUID, allocation size and published timeline value.
On macOS select `METAL`, use the 16 KiB aligned shm file from the wgpu
exporter, pass `registry_id` (unsigned integer) instead of `uuid` and
omit `semaphore_fd`. Publish `value:1` only after the producer's shared
event has completed, as in `ba_fluid_gpu::interop::Export::produce`.
The worker maps that file with `newBufferWithBytesNoCopy`.

```json
{"command":"lease","revision":2,"bsg_path":"scene.bsg","arena_path":"scene.bin","width":512,"height":512,"samples":4,"lease_object":"1142534733420102030405060708090a","lease":{"memory_fd":5,"semaphore_fd":6,"uuid":"0123456789abcdef0123456789abcdef","bytes":256,"vertices":4,"triangles":2,"value":1}}
```

In serve mode wait for `{"released":2,"stats":...}` after the frame
notification before recycling the export. `host_readback_bytes` measures
reads of the lease, excluding final image pixels. Bake and lease commands
run to completion. Revisions must increase across all command types.

## Gate

Build the worker with `BAKU_LIB_DIR` pointing to the dev-76 installation.
Build the separate fixture generator and run the live tests:

```sh
cmake --build "$BA_CYCLES_WORKER_OUT" --target smoke --parallel 4
export BA_CYCLES_WORKER="$BA_CYCLES_WORKER_OUT/package/ba-cycles-worker"
export BA_CYCLES_DEVICES=CPU,OPTIX
cargo test -j 4 --manifest-path tear/Cargo.toml --test mbt_cycles_production \
  -- --nocapture --test-threads=1
```

Set `BA_PROD_OUTPUT` to retain PNG and EXR files. The Linux lease gate
uses the real wgpu exporter and `nvidia-smi` on a single persistent worker.

## Relocatable bundles

Use matching Release archives, headers, dependency SDK and installed resources
from the pinned build. Set `BLENDER_DIR`, `BLENDER_BUILD_DIR`, `BLENDER_LIBDIR`
and `BAKU_LIB_DIR` if they differ from the build script defaults. Fetch the
locked Cargo dependencies once for the offline BLAKE3 source.

```sh
bash tools/build-cycles-worker.sh
bash tools/pack-cycles-worker.sh --out "$HOME/worker-archives" --install
ba-cycles-worker --dump-node-registry
```

`--install` switches `~/.local/bin/ba-cycles-worker` to a content-addressed
installation. Put that directory on `PATH` for automatic discovery. `--prefix`
changes the install prefix. Use `--verify DIR` to check an unpacked bundle.
The packer needs Python 3 on the build host, not on the render machine.
Archive metadata and ordering are normalized for repeatable repacking.
On Windows use `tools/build-cycles-worker.ps1` from a VS developer shell;
the `package` directory contains the executable, adjacent DLLs and data.

The import walk includes the dynamically loaded CPU OIDN plugin. Metal uses
the source kernel tree. OptiX needs the CUDA utility kernels as well as its
PTX files. Device drivers are supplied by the target machine. Use `--slim`
on **both** build and pack (`-Slim` on Windows). To omit OSL and OpenVDB
libraries, provide a matching Cycles build with `WITH_CYCLES_OSL=OFF` and
`WITH_OPENVDB=OFF`. Full-featured archives reference those libraries and
must retain their imports. Slim staging omits OSL-specific OptiX kernels.

## Paired farm proof

Build `cargo build --locked -p ba-farm --example bsg_fleet` on both machines.
With the dev-77 engine on the reference host, set `BSG_FLEET_DIR` to an
absolute working directory and run, once per frame:

```sh
for n in 1 2 3 4; do
  BSG_FRAME=$n cargo test --manifest-path tear/Cargo.toml --test mbt_farm_bsg1 \
    -- --ignored --exact make_dev77_reference
done
```

Start `target/debug/examples/bsg_fleet metal "$(command -v ba-cycles-worker)"`
on Apple Silicon. On Linux start
`target/debug/examples/bsg_fleet home "$(command -v ba-cycles-worker)" "$BSG_FLEET_DIR"`.
Give Linux the Mac's public ID on stdin, then privately deliver Linux's
one-use stdout line to the Mac's stdin. Both GPUs render all four revisions
concurrently for comparison. Each run uses fresh pairing state and an empty
CAS. Diagnostics report leaf bytes, total input (including manifest), cache
hits, receipt throughput and the peak RSS of the renderer child on each host.
Verify committed RGB pixels with:

```sh
cargo test --manifest-path tear/Cargo.toml --test mbt_farm_bsg1 \
  -- --ignored --exact fleet_matches_dev77 --nocapture
```
