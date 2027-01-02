# Geometry: work from the contact out

Start with full dimensions, not arbitrary scale multipliers. Establish the floor, load path and clearances. A pipe needs a bore, a shoulder and a visible connection. Spend triangles where the silhouette or a traveling highlight will reveal them.

- `s.box(name,x,y,z)` and `s.plane(name,x,y)` are flat. `sphere(name,r,n)`, `cylinder(name,r,h,n)`, `cone(name,r,h,n)`, `tube(name,outer,inner,h,n)`, `mesh`, `lathe` and `sweep` use 60° auto normals. `obj.smooth(angle_deg)?` splits sharper edges; `.flat()?` restores facets. Normals cannot round a polygonal outline.
- Native modeling operations return ordinary objects. Round a block with `s.rounded_box("Foot",0.6,0.4,0.08,0.008,4)?`. Use `.bevel(width,segments)?` below half the shortest dimension. One segment makes a chamfer. Avoid a uniform cartoon radius across unrelated parts.
- Read a mesh back with `o.read_mesh()?`, or `o.read_evaluated_mesh()?` with its modifiers, armature and shape keys applied: positions, faces, triangles, UVs, material slot per face, flat faces, sharp edges and the matrix to the world, in the mesh's own space.
- UVs before bake or texture work: `o.uv_layers()`, `o.uv_add("UVMap")`, `o.uv_smart_project()`, `o.uv_lightmap_pack("Lightmap")` and `o.uv_set_active_render(name)`; `o.uv_remove(name)` drops a layer.
- Revolve packed radius/Z pairs. Set `closed` true to connect the last point to the first for a hollow turning, false to cap at the axis. Sweep a simple packed XY polygon along packed XYZ points with `s.sweep(name,xy,xyz)?`.
- Loft rings of packed XYZ points with `s.loft(name, rings: [Vec<f32>], baku.LoftOptions { caps: bool = true, cap_start: Option<bool> = .None, cap_end: Option<bool> = .None, closed: bool = false })?`; a 1-point end ring makes a pointed apex. `s.tube_path(name, path: [f32], baku.TubeOptions { radius: f32 = 0.08, radii: Vec<f32> = [], radii_xy: Vec<f32> = [], segments: u32 = 24u32, caps: bool = true, closed: bool = false, up: Option<[f32; 3]> = .None })?` sweeps a circle with optional per-point X/Y radii, and `s.sweep_with(name, profile: [f32], path: [f32], baku.SweepOptions { scales: Vec<f32> = [], scales_xy: Vec<f32> = [], twist_deg: f32 = 0.0, twists_deg: Vec<f32> = [], caps: bool = true, closed: bool = false, up: Option<[f32; 3]> = .None })?` sweeps a profile with scale and twist. `s.extrude_2d(name, outline: [f32], holes: [Vec<f32>], depth: f32, baku.ExtrudeOptions { z0: f32 = 0.0, caps: bool = true, bevel: f32 = 0.0, bevel_segments: u32 = 1u32 })?` extrudes an outline with holes and bevel. Smooth paths with `baku.spline(pts: [f32], segments: u32, closed: bool)?` and `baku.spline_2d(pts: [f32], segments: u32, closed: bool)?`, and build rings with `baku.ellipse_ring(z: f32, rx: f32, ry: f32, segments: u32)?`. `s.tube` remains the hollow cylinder.
- `a.boolean("difference",b)?` cuts in world space and hides the cutter. Also `"union"`, `"intersect"`. Use watertight solids. `.mirror("x",about)?` includes the reflected copy. Finish topology before UVs and multiple material assignments.
- `.subsurf(levels)?` softens and densifies. `.displace(height,scale,depth)?` moves vertices in local Z by cloud noise; depth controls noise octaves. Subdivide first. Judge rocky terrain against a grazing horizon.

```blood
let rz: Vec<f32> = [0.06,0.0, 0.18,0.0, 0.18,0.04, 0.14,0.05, 0.06,0.05]
let ring = s.lathe("Collar",rz,96,true)?.mat(steel)?
let lip = s.tube("Lip",0.103,0.06,0.04,96)?.on(ring)?.at(0.0,0.0,0.07)?
let gap = baku.clearance(ring,lip)?
```

`.on(parent)?` makes placement local. `.key_loc(frame,x,y,z)?` and `.key_rot(…)?` override static channels. Use `s.frame(f)?` before measuring. Clearance is signed world **bounding-box** separation in metres: positive gap, zero contact, negative overlap. Overlapping boxes do not prove mesh penetration, especially around bores. Confirm with a low side view.

## Bulk instances and point clouds

Instance clouds draw many transformed copies of one prototype mesh through a shared geometry/BLAS, with one owning object transform, visibility and animation:

- `Scene.instances(s: Scene, name: str, prototype: Obj, transforms: [f32]) -> Obj` builds from packed row-major 3x4 affine transforms (12 floats each: row0, row1, row2 with translation in the last column).
- `Obj.instances(o: Obj, name: str, transforms: [f32]) -> Obj` builds directly around prototype `o`; `Obj.instances_at(o: Obj, name: str, positions: [f32]) -> Obj` places at packed xyz with identity rotation and unit scale.
- `Obj.instances_trs(o: Obj, name: str, positions: [f32], rotations: [f32], scales: [f32]) -> Obj` takes packed xyz positions, optional XYZ Euler radians (empty or `3*N`), and optional scales (empty, `N` uniform, or `3*N` xyz).
- `Obj.instances_quat(o: Obj, name: str, positions: [f32], quats: [f32], scales: [f32]) -> Obj` is the same with optional xyzw quaternions (empty or `4*N`).
- `Obj.instance_ids(o: Obj, ids: [u32]) -> Obj`, `Obj.instance_colors(o: Obj, rgba: [f32]) -> Obj` and `Obj.instance_velocities(o: Obj, velocities: [f32]) -> Obj` attach per-instance random ids (`u32`), linear RGBA (4 floats) and local-space velocity (3 floats); `o.attribute("weight", .Point, 1u32, values)?` adds any extra per-instance float attribute.
- `Scene.point_cloud(s: Scene, name: str, positions: [f32], radii: [f32]) -> Obj` builds a native point cloud from packed xyz and one non-negative radius per point. Set its material with `cloud.mat(mat)?`, then `cloud.point_colors(rgba)?` (4 floats per point, linear RGBA), `cloud.point_random(values)?` (1 float per point, feeds Point Info Random), `cloud.point_velocities(velocities)?` (3 floats per point in m/s, persisted as Blender 5.3 `velocity`, driving Cycles per-point velocity motion blur when shutter > 0) or any custom `cloud.attribute(name, .Point, width, values)?`.
- Workbench renders native point clouds as GPU-culled analytic spheres and bulk instances with GPU-driven frustum culling.

All use `needs { Baku } fails { BaError }` and return `Obj` for chaining.

```blood
let post = s.cylinder("Post",0.08,2.4,16)?.at(0.0,0.0,1.2)?
let cloud = post.instances_trs("Posts",[0.0,0.0,0.0, 2.0,0.0,0.0],[0.0,0.0,0.0, 0.0,0.0,1.5708],[1.0,0.75])?
let _ = cloud.instance_ids([11u32,22u32])?
let _ = cloud.instance_colors([1.0,0.2,0.1,1.0, 0.1,0.4,1.0,1.0])?
let _ = cloud.instance_velocities([0.0,0.0,0.0, 0.4,0.0,0.0])?
let dust_mat = s.material("Dust",baku.Pbr { base_color: [0.8,0.8,0.8] })?
let dust = s.point_cloud("Dust",[0.0,0.0,0.5, 0.2,0.1,0.6],[0.05,0.02])?
let _ = dust.mat(dust_mat)?
let _ = dust.point_colors([1.0,0.8,0.4,1.0, 0.5,0.7,1.0,0.8])?
let _ = dust.point_random([0.25,0.75])?
let _ = dust.point_velocities([0.0,0.0,0.0, 0.1,0.0,-0.2])?
```
