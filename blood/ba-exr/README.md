# ba.exr

> [!WARNING]
> **The Blood `ba.exr` package (`blood/ba-exr`) is early pre-alpha and unaudited. Do not use it in production.** APIs will change.

A clean-room, pure-Blood OpenEXR v2 reader and writer (`caps: []`, no FFI, no `unsafe`).

## Format support

- **Pixel types:** `Uint` (32-bit unsigned), `Half` (IEEE 754 binary16), and `Float` (IEEE 754 binary32).
- **Layout:** scanline images and tiled images (`OneLevel`, plus `Mipmap` and `Ripmap` level headers and blocks).
- **Parts:** single-part and multi-part OpenEXR 2.0 files, with the tiled and long-name version flags.
- **Channels:** multi-layer AOV names such as `diffuse.R`, `diffuse.G`, and `Z`, stored in OpenEXR's required lexicographic channel order.
- **Line order:** `IncreasingY`, `DecreasingY`, and `RandomY`.
- **Attributes:** standard `channels`, `compression`, `dataWindow`, `displayWindow`, `lineOrder`, `pixelAspectRatio`, `screenWindowCenter`, `screenWindowWidth`, `tiles`, `name`, `type`, `chunkCount`, and `dwaCompressionLevel`, plus preserved `box2i`, `box2f`, `v2f`, `v2i`, `v3f`, `float`, `double`, `int`, `string`, `chromaticities`, and `opaque` attributes.
- **Codecs:** all 10 standard OpenEXR codecs: `Uncompressed`, `Rle`, `Zips`, `Zip`, `Piz`, `Pxr24`, `B44`, `B44a`, `Dwaa`, and `Dwab`.
- **Deep data:** deep scanline and deep tiled parts are rejected with `Error.Unsupported`.
- **Uncompressed fallback:** when a compressed block would be at least as large as its raw block, the encoder stores the raw block; a chunk whose data size equals the expected raw size is decoded as raw.

## Public API

```blood
pub fn decode(bytes: [u8], limits: Limits) -> Image fails { Error }
pub fn encode(image: Image, options: Options) -> Vec<u8> fails { Error }
```

`decode` validates the magic, version flags, headers, attributes, channel ordering, chunk tables, and block sizes under `Limits`. `encode` writes a single-part or multi-part file from `Image`; `Options` fields left `.None` use each part's `Header` values.

Decoded samples in `ChannelData.samples` are row-major from the data window's minimum Y through maximum Y, in each channel's little-endian wire format. `Part.levels` holds the base level (level `0, 0`), plus any mipmap or ripmap levels.

## Block layout

Every codec consumes and produces the canonical uncompressed block buffer:

1. For each row in the block (a scanline block has `lines_per_block` rows or the remainder; a tile block uses the tile height and width):
2. For each channel in header channel-list order:
3. For each pixel across the row, the channel sample in little-endian wire order (`u32` for `Uint`, `f16` for `Half`, `f32` for `Float`).

Tile edge pixels outside the data window are zero-filled on encode and ignored on decode. Subsampled channels (`xSampling != 1` or `ySampling != 1`) are rejected as `Error.Unsupported`.

## Limits and errors

`Limits` defaults bound width, height, pixel count, parts, channels, chunk bytes, attributes, attribute bytes, levels, and name bytes. All arithmetic is overflow-checked and malformed input fails with `Error` rather than trapping. `Error.Unsupported` marks unsupported features; `Error.LimitExceeded` names the exceeded bound.

## Testing

```sh
blood check .
blood test --release .
blood lint .
```
