# Display view tables

`view.rs` computes Blender 5.3's display views (Standard, AgX, Filmic, Filmic
Log, Raw, Khronos PBR Neutral, False Color, ACES 1.3, and ACES 2.0, with all
AgX, Filmic, False Color, and ACES looks, white balance, and curve mapping)
across Blender's displays (sRGB, Display P3, Rec.1886, Rec.2020, Rec.2100-PQ,
and Rec.2100-HLG). The matrices, log shapers, grading parameters and the order
of operations are those of Blender's `datafiles/colormanagement/config.ocio`,
SHA-256 `066a440ed1c02551fa3cacbb3af5d22d2efde7e4da5f2c14dffcca00c47751a0`.
The tables that configuration loads from files are bundled here unchanged in
value:

| File | Source | Size |
| --- | --- | --- |
| `agx_base_srgb.lut.gz` | `luts/AgX_Base_sRGB.cube` | 57³ |
| `luminance_compensation.lut.gz` | `luts/luminance_compensation_bt2020.cube` | 37³ |
| `filmic_desat.lut.gz` | `filmic/filmic_desat_33.cube` | 33³ |
| `filmic_contrast.lut.gz` | `filmic/filmic_to_*.spi1d`, lowest contrast first | 7 × 4096 |
| `agx_false_color.lut.gz` | `luts/AgX_False_Color.spi1d` | 4096 × 3 |

AgX by Troy Sobotka, further developed by Zijun Eary Zhou, Mark Faderbauer and
Sakari Kapanen. Filmic by Troy Sobotka. Khronos PBR Neutral by the Khronos
Group. ACES 1.3 / 2.0 by the Academy Software Foundation.

## Packing

A cube is its entries in file order (red fastest), three channels each. Every
component is the decimal in the file times 10^7, rounded to an integer; what is
stored is the wrapping 32-bit difference from the preceding entry's value in the
same channel (initially zero), little-endian. The curves file holds the seven
1D tables one after another, from `filmic_to_0-35_1-30` to `filmic_to_1.20_1-00`
(the fourth, `0-70_1-03`, is the base curve); each value is the wrapping
difference of its IEEE 754 single bits from the preceding value's in the same
table. `agx_false_color.lut.gz` uses the same 10^7 wrapping-delta packing over
4096 RGB triplets. Each stream is compressed with gzip at level 9 without a
timestamp.
