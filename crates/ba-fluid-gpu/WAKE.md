# Boat wake bake

`ba_fluid_gpu::wake` produces deterministic unlit wake AOVs on a regular
top-down pixel grid. `wake::bake` writes synchronized EXR and PNG8 sequences
plus `metadata.json`.

## Physical model and time

The transom is fixed; water travels aft (+y) at `v_boat_m_s`. Starboard
is +x. Each prop has independent position, radius and immersion. This
reduced-order model superposes a stationary Kelvin pattern and linear
shallow-water characteristics (effective depth: half the beam) with prop wash.
A draining cellular film moves in material coordinates. Bubble opacity is
composited from three depth strata independently of the surface, and spray
depends on wave breaking and prop immersion.

The absolute clock repeats every two seconds. The example reports a
seamless loop only for whole periods. Use `--no-seamless-loop` to turn
off the marker. Re-baking removes the previous completion marker before
writing the first plane; readers should wait for `metadata.json`.

## Output layout

Frames are zero-based and zero-padded to four digits. Every frame writes all
seven planes to both formats before the next frame starts, and
`metadata.json` is published atomically only after every frame succeeded.

```text
<out_dir>/
  exr/
    coverage_0000.exr
    bubble_opacity_0000.exr
    spray_0000.exr
    height_0000.exr
    normal_x_0000.exr
    normal_y_0000.exr
    normal_z_0000.exr
    ...
  png/
    coverage_0000.png
    bubble_opacity_0000.png
    spray_0000.png
    height_0000.png
    normal_x_0000.png
    normal_y_0000.png
    normal_z_0000.png
    ...
  metadata.json
```

All planes are row-major, origin top-left, width `WakeConfig::width` and
height `WakeConfig::height`. Plane mapping:

| Plane | EXR channel | EXR range / unit | PNG8 encoding |
| --- | --- | --- | --- |
| `coverage` | `Y` F32 | `[0, 1]` | linear unit |
| `bubble_opacity` | `Y` F32 | `[0, 1]` | linear unit |
| `spray` | `Y` F32 | `[0, 1]` | linear unit |
| `height` | `Y` F32 | signed metres | fixed signed range `[-2, +2] m` |
| `normal_x` | `Y` F32 | signed component `[-1, 1]` | signed remap |
| `normal_y` | `Y` F32 | signed component `[-1, 1]` | signed remap |
| `normal_z` | `Y` F32 | signed component `[-1, 1]` | signed remap |

## Linear unlit encoding

The EXR sequence is authoritative: single-channel `Y`, IEEE F32,
uncompressed OpenEXR, raw linear values. No light, exposure, tone mapping,
gamma, sRGB transfer or alpha premultiplication is applied. `height` is
written as signed metres and each normal component is written raw with its
sign intact (`normal = (normal_x, normal_y, normal_z)`).

The PNG sequence is a preview of the same samples: 8-bit grayscale,
non-interlaced, with no `gAMA`, `sRGB` or `iCCP` chunk and no gamma curve.
Quantization uses no extra scale factor:

* unit planes (`coverage`, `bubble_opacity`, `spray`):
  `code = round(clamp(v, 0, 1) * 255)`;
  decode `v = code / 255`.
* signed normals (`normal_x`, `normal_y`, `normal_z`):
  `code = round((clamp(n, -1, 1) * 0.5 + 0.5) * 255)`;
  decode `n = code / 255 * 2 - 1`. Zero maps to 128.
* signed height:
  `code = round(clamp((h_m + 2) / 4, 0, 1) * 255)`;
  decode `h_m = -2 + code / 255 * 4`. Values outside `[-2, +2] m` clip
  in PNG only; the EXR retains the exact float value.

The public helpers `encode_unit8`, `encode_normal8`, `encode_height8`,
`decode_unit8`, `decode_normal8` and `decode_height8` implement these
formulas.

## Metadata

`metadata.json` contains exactly these fields:

```json
{
  "meters_per_px": 0.04,
  "transom_px": [256.0, 70.0],
  "fps": 60.0,
  "frame_count": 120,
  "seamless_loop": true
}
```

* `meters_per_px` — metres per pixel in both axes.
* `transom_px` — transom position in pixel coordinates `[x, y]`.
* `fps` — frame rate used for timestamp sampling.
* `frame_count` — number of frames, indexed `0..frame_count`.
* `seamless_loop` — when true, frame `frame_count - 1` wraps directly to
  frame `0` with no duplicated end frame.

Frame `i` is sampled at `t_ns = round(i * 1e9 / fps)`. For 2 s at 60 fps
that is 120 frames, `i = 0..119`, spanning `[0, 2 s)`, so a periodic wake
loops without a duplicate frame.

## Example benchmark (120 frames, 2 s at 60 fps, twin outboard)

```sh
cargo run --release -j4 -p ba-fluid-gpu --example wake_bake -- \
  --out wake-out --frames 120 --fps 60 --bench
```

Defaults are 120 frames at 60 fps with a seamless loop and the twin-outboard
`WakeConfig::default()`. The example prints one JSON `WAKE_BENCH` record on
stdout comparing:

* `gpu_ms` — sum of `WakeGpu::frame` call time (GPU evaluation and readback).
* `total_ms` — whole run wall time from frame 0 through EXR/PNG writes and the
  final `metadata.json` publication.
* `gpu_ms_per_frame` and `total_ms_per_frame` — the same values divided by
  `frame_count`.

With `--bench` it also writes that record to `benchmark.json` in the output
directory. On a Linux RTX 5090 at 512×384, the 120-frame twin-outboard
example measured 3.13 ms/frame including GPU readback and 14.64 ms/frame
including all fourteen images per frame and the metadata file.

## Rust API

```rust
use ba_fluid_gpu::wake::{WakeConfig, WakeGpu};
use ba_fluid_gpu::wake::bake::{self, SequenceOptions};

let gpu = WakeGpu::new()?;
let config = WakeConfig::default();
let options = SequenceOptions::new(60.0, 120, true)?;
let out = std::path::Path::new("wake-out");
bake::bake_sequence(out, &config, &options, |frame| {
    let t_ns = bake::frame_timestamp_ns(frame, options.fps)?;
    gpu.frame(&config, t_ns).map_err(|e| ba_fluid_gpu::FluidError::GpuExecution(e.to_string()))
})?;
```

For custom synchronization or timing, call `bake::write_frame` per frame and
`bake::write_metadata` last.
