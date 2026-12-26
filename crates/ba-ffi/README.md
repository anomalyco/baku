# Baku standalone ABI

`include/baku.h` is the public contract. This library uses the Rust scene, blend, geometry, animation
and fluid engines directly. Rendering invokes `ba-cycles-worker`. The
prebuilt SDK ships it in `lib/cycles`: pass `NULL` or `""` as the worker and
the library finds it beside itself, with no environment to set. An explicit
path, `BA_CORE_CYCLES_WORKER` or `BA_CYCLES_WORKER` selects another one. A
renderer is not required for scene, deformation or mask calls.

## Prebuilt SDK

Download `baku-lib-<version>-<platform>` from [GitHub Releases](https://github.com/anomalyco/baku/releases)
or `https://anoma.ly/release/baku/cli/stable/lib-<platform>` (`dev` for previews).
Extract the Linux `linux-x64.tar.zst` or macOS `darwin-arm64.tar.xz` archive
and point `sdk` at the extracted directory:

```sh
sdk="/absolute/path/to/baku-lib-<version>-<platform>"
export PKG_CONFIG_PATH="$sdk/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
cc -std=c11 main.c $(pkg-config --cflags --libs baku) -o app
```

`baku.pc` adds the SDK library directory to the link rpath
(`-Wl,-rpath,$sdk/lib`), so the binary loads `libba_ffi.so` or
`libba_ffi.dylib` without `LD_LIBRARY_PATH` or `DYLD_LIBRARY_PATH`. If the
library is installed elsewhere, adjust `Libs` or add the directory with the
platform's linker flag.

On Windows extract `windows-x64.zip` into its own directory. Use `include`
for headers, link `lib\ba_ffi.dll.lib` with MSVC and put the SDK's `bin` on
`PATH`. To copy `bin\ba_ffi.dll` beside your executable instead, copy
`lib\cycles` there too, as `cycles`.

## From source

Build with Rust's unwinding runtime (the default).

```sh
cargo tree --locked -p ba-ffi -p ba-fluid-gpu --target all
CARGO_PROFILE_RELEASE_OPT_LEVEL=s CARGO_PROFILE_RELEASE_LTO=thin \
  CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 CARGO_PROFILE_RELEASE_STRIP=symbols \
  cargo build --locked --release -p ba-ffi
ldd target/release/libba_ffi.so   # macOS: otool -L target/release/libba_ffi.dylib
out="$(mktemp -d)"
cc -std=c11 -Wall -Wextra -Werror -Icrates/ba-ffi/include \
  crates/ba-ffi/tests/smoke.c -Ltarget/release -lba_ffi \
  -Wl,-rpath,"$PWD/target/release" -o "$out/test_ffi"
(cd "$out" && ./test_ffi)
```

Run `test_ffi /absolute/path/to/ba-cycles-worker` for beauty and multi-pass
renders (`test_ffi ""` against the SDK, which ships its worker). Append
`rig.blend Armature` to exercise rig evaluation. The example
writes in the current directory. Windows builds produce `ba_ffi.dll`.

## Ownership and evaluation

* Check each returned status. Copy `ba_last_error()` before making the next
  status call on that thread. No allocation crosses the ABI.
* Handles are process-local 64-bit IDs. Operations on one handle serialize.
  A free removes the handle immediately; a call that acquired it first may
  finish. An engine panic invalidates further work on the affected locked
  handle; it can still be freed. Caller-owned pointers must obey the header
  contract; arbitrary non-null addresses cannot be validated by C or Rust.
* A new scene has a camera and light. Insert triangle meshes, update TRS,
  then save a `.blend` or export a BSG1 descriptor and its matching arena.
  Use distinct files. An untouched opened file saves byte-for-byte. After
  edits the writer exports a **static snapshot**: use a new output path.
  Animation data, constraints, arbitrary node trees and non-mesh authoring
  state are not preserved by the static writer. Rig evaluation samples the
  original file, not a previous deformation.
* BSG1 preserves packed and document-relative PNG textures feeding Principled
  Base Color or Emission Color. Use BSG1 after editing textured scenes;
  the static blend writer cannot retain image nodes. For named passes use
  `ba_render_bsg1_with_options` with transparent film **or** the mesh
  ordinal plus one as the holdout ID (see `include/baku.h`).
* `ba_geonodes_eval` applies a transform and optional subdivision to a mesh,
  replacing its geometry. The geometry engine can fall back to CPU when
  no compatible GPU is found.
* `ba_fluid_step_ns` evaluates absolute time. Request masks from one step
  before advancing. Serialize that sequence in the host if several threads
  share a simulation. No display transform is applied. See the fluid crate's
  wake example for offline sequences.

## Film ABI coverage

Recompile C hosts with the matching header: `BaCamera` and `BaFilm` now carry
shutter settings. Zero-initialize both. The `Baku` service declares every
export in `baku.h`. The hot path passes numeric records, slices, UTF-8 names
and scene-local ordinals directly to Rust.

| Engine | Film surface |
|---|---|
| ba-core, ba-scene-graph | BSG1 snapshots, transforms, rig sampling, procedural graphs, image/IES data, stop ramps, point/corner/face attributes, morph tracks, ray masks, holdout and shadow catcher, projected decals, camera/object/deform motion |
| ba-fluid-gpu | Live jets, colliders, spray, sequence playback, Beer–Lambert layers, velocity blur, rain, shore masks, shallow water, films, beads, smoke/VDB and wake masks |
| ba-cloth-gpu | Cloth and volumetric soft-body bakes, weights, animated mesh colliders, presets or custom materials; layered garments on evaluated bodies |
| ba-rigid-gpu | Multi-body world bakes with dynamic and keyed bodies, box/sphere/capsule/hull/mesh shapes |
| ba-hair-gpu | Optional rod dynamics for Cycles curves, wind, sphere contact and fibre settings |
| ba-cycles-worker | Beauty, contact sheets, named multilayer EXR passes, AO/clay overrides and UV baking |

For the socket vocabulary and numerical contracts see the [shader guide](../../bindings/blood/references/shader.md)
and [dynamics guide](../../bindings/blood/references/dynamics.md). Worker service
control, external device leases, editor sessions and internal simulation
debugging APIs are outside this film interface.

## Blood

See [the film SDK](../../bindings/blood/SKILL.md) for scene authoring and Cycles stills and sheets.

Copy `bindings/blood/{assets,baku,film,fluid,model,objects,shader}.blood` into your host and include the C symbols
from the example manifest in its FFI policy. The checked wrappers use `Baku`
as an explicit service. The manifest's `Link` blocks use `libs: ["ba_ffi"]`,
with `ld_flags` setting `@executable_path/../lib` and
`@loader_path/../lib` on macOS.
On macOS, place the built binary in a sibling directory of `lib/` (such as
`bin/`) so the `@executable_path/../lib` and `@loader_path/../lib` rpaths load
the library without `DYLD_LIBRARY_PATH`. On Linux, Blood 0.0.23 refuses
`$ORIGIN` in `package.blood` `ld_flags`, so pass `LD_LIBRARY_PATH="$sdk/lib"`
(or install `libba_ffi.so` in a system library directory / run
`patchelf --set-rpath '$ORIGIN/lib'`). For C callers,
`pkg-config --cflags --libs baku` embeds the SDK rpath directly.

With the prebuilt SDK:

```sh
sdk="/absolute/path/to/baku-lib-<version>-<platform>"
out="$sdk/blood"
mkdir -p "$out"
cp "$sdk"/bindings/blood/*.blood "$out/"
cp -R "$sdk/bindings/blood/examples" "$out/"
(
  cd "$out"
  blood load . && blood check && blood lint
  LIBRARY_PATH="$sdk/lib" blood build baku.main -o smoke
  if [ "$(uname -s)" = Linux ]; then
    env -i PATH=/usr/bin:/bin HOME="$PWD" LD_LIBRARY_PATH="$sdk/lib" ./smoke
  else
    env -i PATH=/usr/bin:/bin HOME="$PWD" ./smoke
  fi
)
```

From a source checkout, build the library first and place the Blood binary
beside it (or keep `LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH` set for a scratch
directory):

```sh
libdir="$PWD/target/release"
out="$(mktemp -d)"
cp bindings/blood/*.blood "$out/"
cp -R bindings/blood/examples "$out/"
(cd "$out" && blood load . && blood check && blood lint &&
 LIBRARY_PATH="$libdir" blood build baku.main -o "$libdir/baku-smoke" &&
 LD_LIBRARY_PATH="$libdir" DYLD_LIBRARY_PATH="$libdir" "$libdir/baku-smoke")
```

The smoke program exercises mesh creation, transforms, geometry nodes,
file round trips, export, failure statuses and all five mask reads. Against
the SDK it also renders `beauty.exr` with the bundled worker.
## Raw Farm C ABI and `baku.blood`

`include/baku.h` and `bindings/blood/baku.blood` (`extern service BakuFarm`) expose raw, binary-first `ba-farm` primitives with zero arbitrary peer, frame, job or payload caps:

* **Lifecycle & local broker attach:** `ba_farm_connect` (`watch.sock` / `control.sock` + `.cap`), `ba_farm_start_home`, `ba_farm_start_worker`, `ba_farm_endpoint_info` / `ba_farm_endpoint_info_free`, `ba_farm_issue_invite`, `ba_farm_shutdown`, `ba_farm_free`.
* **Peer roster & kernel-waitable watch stream:** `ba_farm_peers` / `ba_farm_peers_free`, `ba_farm_watch_open`, `ba_farm_watch_fd` (OS `poll`/`epoll`/`kqueue`/`WSAPoll` descriptor), `ba_farm_watch_poll`, `ba_farm_watch_close`.
* **Job submission, control & frame store:** `ba_farm_submit_scene` (`.blend` or raw `BSG1` snapshot/sequence, explicit `int32_t` frame arrays or `start..=end` step, PNG/EXR/RGBA8), `ba_farm_job_status`, `ba_farm_job_wait` (with optional `BaFarmFrameCallback`), `ba_farm_job_cancel`, `ba_farm_job_read_frame` (`BaBytes` / `ba_bytes_free`).
* **BLAKE3 content-addressed store & QUIC mesh staging:** `ba_farm_cas_put`, `ba_farm_cas_has`, `ba_farm_cas_get`.
* **Cloud pod control:** `ba_farm_cloud_list_pods` / `ba_farm_cloud_pods_free`, `ba_farm_cloud_scale`, `ba_farm_cloud_terminate`.