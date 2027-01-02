# ba.csg

Pure-Blood watertight manifold 3D boolean CSG on triangle meshes: `union`, `difference` and
`intersection`, with validated closed 2-manifold output.

`caps: []`, zero dependencies beyond `std`, zero FFI, zero `unsafe`, and zero C shims.
Geometry is stored in `f64`; exact expansion-arithmetic `orient2d` and `orient3d` predicates
provide deterministic signs for triangulation and topology decisions.

## Algorithm

1. Validate both input meshes as finite, closed, consistently oriented 2-manifolds (`Mesh.validate`).
2. Broadphase triangles with bounding boxes (`Bounds`) and compute all triangle-triangle
   intersections, including edge-triangle contacts and coplanar overlaps.
3. Intern original vertices and intersection vertices in one shared canonical `VertexPool`
   (deterministic quantized-cell welding) so both meshes use the exact same split vertices.
4. Retriangulate every intersected triangle in its dominant 2D projection with constrained
   triangulation, preserving boundary and intersection edges and eliminating T-junctions.
5. Classify each sub-triangle with the generalized winding number against the other mesh,
   applying coplanar normal-alignment rules, then retain the faces selected by `BooleanOp`.
6. Weld by shared pool id, drop unused positions and degenerate slivers, split any remaining
   T-junction edges, and validate the result (`is_closed`, `is_manifold`, exact Euler `V - E + F`).

## Types

- `Vec2`, `Vec3`, `Mat3`, `Bounds`: `f64` vectors, a row-major 3x3 linear map, and closed boxes.
- `Mesh`: `positions: Vec<Vec3>` and `triangles: Vec<[u32; 3]>` with outward counter-clockwise winding.
- `BooleanOp`: `.Union`, `.Difference` (`a \ b`), `.Intersection`.
- `Error`: `NonFinite`, `InvalidIndex`, `DegenerateTriangle`, `DuplicateTriangle`, `OpenMesh`,
  `NotManifold`, `InvalidTransform`, `InvalidPrimitive`, `InvalidPolygon`, `TriangulationFailed`,
  `CorefinementFailed`.
- `VertexPool`, `SplitTriangle`, `Corefinement`: shared split representation returned by `corefine`.

## Mesh operations

- Construction: `Mesh.new()`, `Mesh.from_triangles(positions, triangles)`.
- Validation and invariants: `validate()`, `is_closed()`, `is_manifold()`,
  `euler_characteristic()`, `signed_volume()`, `surface_area()`, `bounds()`.
- Transforms: `transform(linear, translation)`, `translate(delta)`, `scale(factor)`,
  `rotate_axis_angle(axis, angle)` (radians; reflections flip winding to keep outward normals).

## Primitives

`cube`, `box_mesh`, `sphere`, `cylinder`, `cone`, `tetrahedron`, and `extrude` (simple 2D
polygon extruded into a closed prism). Every primitive is strictly closed and 2-manifold with
outward winding and Euler characteristic 2.

## Boolean operations

`boolean(a, b, op)`, plus `union(a, b)`, `difference(a, b)` and `intersection(a, b)`.
`winding_number(point, mesh)` returns `1.0` inside an outward closed mesh, `0.0` outside and
about `0.5` on its boundary. `corefine(a, b)` exposes the shared split representation, and
`triangulate_polygon` / `triangulate_convex` expose the 2D constrained triangulators.

## Example

```blood
let a = ba.csg.cube(2.0)?
let b = ba.csg.sphere(1.2, 12, 24)?
let result = ba.csg.difference(a, b)?
assert result.is_manifold()
assert result.euler_characteristic() == 2
```
