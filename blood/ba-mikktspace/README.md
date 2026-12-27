# ba.mikktspace

Pure-Blood implementation of Morten S. Mikkelsen's MikkTSpace tangent-space generation for
triangle and quad meshes: no capabilities (`caps: []`), no FFI and no `unsafe`.

```blood
let mesh = ba.mikktspace.Mesh {
    positions: positions
    normals: normals
    texcoords: texcoords
    face_vertex_counts: counts
    indices: indices
}
let tangents = ba.mikktspace.generate(mesh)?          // one Tangent per face-vertex
let spaces = ba.mikktspace.generate_tangent_spaces(mesh)?  // tangent, bitangent, magnitudes, orientation
```

| Entry | Does |
|---|---|
| `generate(mesh, options = Options {})` | Returns per-face-vertex unit tangent and sign for basic normal mapping |
| `generate_tangent_spaces(mesh, options = Options {})` | Also returns unit bitangent, true UV magnitudes and orientation |
| `Options.angular_threshold_deg` | Maximum adjacent face-normal angle that may share an averaged tangent (default 180) |
| `Error` | Input-buffer, face-size, index, finiteness and option failures |

## Contract

- **Faces and welding.** Each face has 3 or 4 face-vertices. Quads split along their shorter
  position diagonal, then the shorter texture-coordinate diagonal, with a midpoint tie-break.
  Face-vertices with identical position, normal and texture coordinates weld into one vertex.
- **Order independence.** Face order, cyclic rotation of face vertices and the presence of
  degenerate primitives do not change tangents for the same corner.
- **Averaging.** Tangent contributions are angle-weighted per face corner and averaged over
  connected incident triangles that share the same orientation flag and (when the threshold is
  below 180 degrees) face-normal angle. Mirrored-UV, split-UV and hard-normal seams split groups.
- **Evaluation.** The summed tangent and bitangent are Gram-Schmidt projected onto the vertex
  normal and normalized. `Tangent.sign` is `+1.0` for orientation-preserving UVs and `-1.0`
  for mirrored UVs, so `sign * cross(normal, tangent)` reconstructs the UV bitangent.
- **Degenerate input.** Collapsed 3D triangles and zero-area texture mappings never contribute
  to averages; they inherit from a compatible group at their welded vertex or receive a finite
  axis-aligned fallback tangent. All outputs remain finite.
- **Validation.** Mismatched buffer lengths, unindexed length mismatches, wrong face vertex
  counts, out-of-range indices, non-finite vertices and invalid options fail with `Error`
  without trapping or partial results.
