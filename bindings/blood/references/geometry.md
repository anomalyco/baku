# Geometry: work from the contact out

Start with full dimensions, not arbitrary scale multipliers. Establish the floor, load path and clearances. A pipe needs a bore, a shoulder and a visible connection. Spend triangles where the silhouette or a traveling highlight will reveal them.

- `s.box(name,x,y,z)` and `s.plane(name,x,y)` are flat. `sphere(name,r,n)`, `cylinder(name,r,h,n)`, `cone(name,r,h,n)`, `tube(name,outer,inner,h,n)`, `mesh`, `lathe` and `sweep` use 60° auto normals. `obj.smooth(angle_deg)?` splits sharper edges; `.flat()?` restores facets. Normals cannot round a polygonal outline.
- Native modeling operations return ordinary objects. Round a block with `s.rounded_box("Foot",0.6,0.4,0.08,0.008,4)?`. Use `.bevel(width,segments)?` below half the shortest dimension. One segment makes a chamfer. Avoid a uniform cartoon radius across unrelated parts.
- Read a mesh back with `o.read_mesh()?`, or `o.read_evaluated_mesh()?` with its modifiers, armature and shape keys applied: positions, faces, triangles, UVs, material slot per face, flat faces, sharp edges and the matrix to the world, in the mesh's own space.
- UVs before bake or texture work: `o.uv_layers()`, `o.uv_add("UVMap")`, `o.uv_smart_project()`, `o.uv_lightmap_pack("Lightmap")` and `o.uv_set_active_render(name)`; `o.uv_remove(name)` drops a layer.
- Revolve packed radius/Z pairs. Set `closed` true to connect the last point to the first for a hollow turning, false to cap at the axis. Sweep a simple packed XY polygon along packed XYZ points with `s.sweep(name,xy,xyz)?`.
- `a.boolean("difference",b)?` cuts in world space and hides the cutter. Also `"union"`, `"intersect"`. Use watertight solids. `.mirror("x",about)?` includes the reflected copy. Finish topology before UVs and multiple material assignments.
- `.subsurf(levels)?` softens and densifies. `.displace(height,scale,depth)?` moves vertices in local Z by cloud noise; depth controls noise octaves. Subdivide first. Judge rocky terrain against a grazing horizon.

```blood
let rz: Vec<f32> = [0.06,0.0, 0.18,0.0, 0.18,0.04, 0.14,0.05, 0.06,0.05]
let ring = s.lathe("Collar",rz,96,true)?.mat(steel)?
let lip = s.tube("Lip",0.103,0.06,0.04,96)?.on(ring)?.at(0.0,0.0,0.07)?
let gap = baku.clearance(ring,lip)?
```

`.on(parent)?` makes placement local. `.key_loc(frame,x,y,z)?` and `.key_rot(…)?` override static channels. Use `s.frame(f)?` before measuring. Clearance is signed world **bounding-box** separation in metres: positive gap, zero contact, negative overlap. Overlapping boxes do not prove mesh penetration, especially around bores. Confirm with a low side view.
