# Linear compositor

Set a timeline grade through `grade.set` or `ba edit conform --args`:

```json
{
  "op": "grade.set",
  "grade": {
    "filter": "lanczos3",
    "exposure_milli_ev": -250,
    "look": "agx",
    "bloom": { "threshold": 0.8, "strength": 0.2, "radius": 6, "tint": [1, 0.95, 0.9] },
    "correction": { "saturation": 1.08, "vignette": 0.2, "dither": 1 }
  }
}
```

`ba edit build`, `conform` and `export` default to `--gpu auto`. `--gpu`
and `--gpu=true` allow hardware; `--gpu=false` skips device discovery. This
is a runtime preference, not a project edit. Hardware failure, no device or
exceeding the 1.5 GiB working-set budget uses the Rust CPU implementation.
A cached master or segment can be reused across devices; use independent
projects for cold comparisons.

The new path is active for any new grade field, an EXR bin image or an
`over` join. Otherwise existing cuts keep their RGB8 exposure/transition
tables and phone profile's triangle resize. New grade fields are omitted
when absent, preserving serialized legacy projects and their cache keys.

- Inputs are canvas-sized. Register linear Rec.709 HALF or FLOAT OpenEXR
  stills as `media.set` images and use `{"kind":"image","media":"id"}`.
  EXR RGB is associated; PNG RGB uses the sRGB transfer and straight alpha.
  Sequence conform still uses the verified PNG frame store. `Plan` also
  accepts predecoded linear RGBA buffers and arbitrary output sizes.
- Dissolve, dip and wipe retain both endpoints. `over` uses the incoming
  premultiplied source over the outgoing handle for the entire join.
  The two-pass scaler uses normalized pixel-centred Lanczos-3 or `mitchell`
  (B=C=1/3). Support grows with the reduction ratio. Equal axes bypass filtering.
- Exposure and `temperature`/`tint` are linear gains in stops (positive
  temperature boosts red and reduces blue; positive tint boosts green).
  `correction` accepts RGB triples for CDL `slope`, `offset`, `power`,
  then `lift`, `gamma`, `gain`, followed by Rec.709 saturation and vignette.
  Bloom thresholds the peak channel and uses 1–6 normalized half-resolution
  levels with Dual Kawase reconstruction. Strength is additive in linear light.
- `look` is `agx`, `agx_punchy`, `agx_medium_high_contrast` or `aces`
  (ACES 1.3 SDR). Omit it for the standard sRGB OETF. `dither` is TPDF
  amplitude in 8-bit code values; its pattern is fixed for repeatable holds.
  Output is sRGB8, handed to the existing profile conversion and codec.
  A display transform does not turn the existing HDR10 profile into a
  scene-linear HDR master.

## Display tables

The four bundled tables sample Blender 5.3's OpenColorIO display transforms,
including its AgX gamut mapping and look transforms, rather than using an
analytic sigmoid fit. These are finite-resolution approximations. The
CPU/GPU tolerance is relative to the shared sampled transform, not a claim
of bit identity with an arbitrary Blender installation.

Source: Blender `datafiles/colormanagement/config.ocio` SHA-256
`066a440ed1c02551fa3cacbb3af5d22d2efde7e4da5f2c14dffcca00c47751a0`.
AgX by Troy Sobotka, further developed by Zijun Eary Zhou, Mark Faderbauer
and Sakari Kapanen. ACES transforms use the OpenColorIO built-ins.

To regenerate with `ociobakelut` 2.5.1, add this entry under `colorspaces:`
in a copy alongside the original config and set `OCIO` to that copy:

```yaml
  - !<ColorSpace>
    name: Baku Log
    from_scene_reference: !<GroupTransform>
      children:
        - !<ColorSpaceTransform> {src: ACES2065-1, dst: Linear Rec.709}
        - !<LogAffineTransform> {base: 2, lin_side_offset: 0.000244140625, log_side_slope: 0.04166666666666667, log_side_offset: 0.5}
```

Run `ociobakelut --inputspace 'Baku Log' --format iridas_cube --cubesize 65
--stdout --displayview sRGB AgX` for `agx`; add `--looks 'AgX - Punchy'`
or `--looks 'AgX - Medium High Contrast'` for `punchy` or `contrast`.
For `aces` use `--displayview sRGB 'ACES 1.3'` instead. Skip the cube header.
In file order, clamp each f32 component to [0,1], multiply by 65535 and
round to u16. Store the wrapping difference from the preceding value of
the same channel (initially zero) as little-endian RGB triples. Compress
with `gzip -n9`. No OCIO dependency is needed at runtime.

## Verification

```sh
cargo test --locked -p ba-edit --test compositor -- --ignored native_compositor
cargo test --locked --manifest-path tear/Cargo.toml --test pbt_edit_gpu
cargo run --locked --release -p ba-edit --example compositor -- 120
```

The benchmark loads two held EXR plates once per size. Wall time includes
host uploads, both scaling passes, crossfade, grade, six bloom levels,
display conversion, readback and RGB packing. File generation, EXR decoding,
comparison and movie encoding are outside the timer. Hardware timestamps
span the first through last compute pass and can include GPU scheduling delays.
The optional second argument is a proof directory for PNGs and raw 1080p RGB.
