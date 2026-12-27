# ba.fbx

Pure-Blood FBX 7.x (7.1-7.7, default 7.4 = 7400) binary and ASCII reader and writer
(`namespace ba.fbx`, `caps: []`, zero FFI, zero `unsafe`, zero dependencies).

## Layout

- `types.blood` - DOM (`Document`, `Node`, `Property`, `PropertyKind`), scene types
  (`Scene`, `Model`, `Mesh`, `Material`, `Skeleton`, `Skin`, `Animation`), `Error`,
  `Limits`, `Options`, KTime and object-name helpers, and shared zlib helpers.
- `binary.blood` / `binary_tests.blood` - 32-bit (v < 7500) and 64-bit (v >= 7500) binary
  reader and writer, uncompressed and zlib-compressed arrays, footer checks, and `decode`
  auto-detection.
- `ascii.blood` / `ascii_tests.blood` - FBX 7.x ASCII parser and formatter, including
  comments, typed arrays, strings, and `::` / `\0\1` object-name conversion.
- `scene.blood` / `scene_tests.blood` - `Scene.from_document` and `Scene.to_document`
  for models, meshes and layers, materials, skins, skeletons, and animations.

## DOM and Codec

```blood
pub fn ba.fbx.decode(bytes: [u8], limits: Limits) -> Document fails { Error }
pub fn ba.fbx.decode_binary(bytes: [u8], limits: Limits) -> Document fails { Error }
pub fn ba.fbx.encode_binary(doc: Document, options: Options) -> Vec<u8> fails { Error }
pub fn ba.fbx.parse_ascii(bytes: [u8], limits: Limits) -> Document fails { Error }
pub fn ba.fbx.format_ascii(doc: Document) -> str
```

- Binary: 21-byte magic `"Kaydara FBX Binary  \0"` plus `0x1A 0x00` and a `u32`
  version; 13-byte null records for versions below 7500 and 25-byte null records for 7500 and
  above; strict limits for input size, depth, node count, array length, string length, and
  decompressed bytes.
- Properties: `Bool` (`C`), `I16` (`Y`), `I32` (`I`), `I64` (`L`), `F32` (`F`),
  `F64` (`D`), `String` (`S`), `Raw` (`R`), and arrays `BoolArray` (`b`),
  `I32Array` (`i`), `I64Array` (`l`), `F32Array` (`f`), `F64Array` (`d`).
- ASCII: comments (`;`), `Name: prop, prop { ... }`, typed arrays `*N { a: v0,v1,... }`,
  quoted strings, integers, floats and scientific notation, `T`/`F` or `Y`/`N`, and
  `::` <-> `\0\1` object names.
- `Options.version` selects the output record width; `Options.arrays` selects uncompressed or
  zlib-compressed binary arrays.

## Scene

```blood
pub fn ba.fbx.Scene.from_document(doc: Document) -> Scene fails { Error }
pub fn ba.fbx.Scene.to_document(scene: Scene) -> Document
```

`Scene` carries model hierarchy and local transforms, mesh positions and decoded polygons
(`PolygonVertexIndex` negative-XOR end markers), normal/UV layers with all mapping and
reference modes, material indices, Lambert/Phong materials with optional texture filenames,
skin clusters with vertex weights and bind matrices, skeletons, and animation stacks with
KTime key times (`46_186_158_000` ticks per second).

## Tests

```sh
cd blood/ba-fbx
blood check .
blood test --release .
blood lint .
```
