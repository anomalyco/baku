# Diagnose what changed on screen

Start with one bad frame, the frame before it and one isolated control. Record camera, seed, device and resolution. Change one parameter. Reopen every result at display size and inspect the critical crop at 100%.

## Agent iteration loop

**Frame → inspect → edit → diff.** In a film builder with two objects `a` and `b`:

```blood
let f = baku.Film { width: 512, height: 512, samples: 16, device: "OPTIX" }
s.frame(8)?
let cam = s.camera_fit([a,b],f,0.6,0.35,0.82,55.0)?
s.shot(baku.Shot { name: "Locked", frame: 8, camera: cam })?
let center = cam.project(f,cam.target)?
let world = cam.unproject(f,center)?
let gap = baku.clearance_exact(a,b)?
let collisions = s.overlaps([a,b])?
let cuts = a.section([0.0,0.0,0.2],[0.0,0.0,1.0])?
s.views("four_angles",f,"scale.png",baku.Views { frame: 8, rulers: true, targets: [a,b] })?
s.render(f,"before.png",8)?
// Make one edit here. Keep the shot locked.
s.render(f,"after.png",8)?
let stats = baku.image_stats("after.png")?
let diff = baku.visual_diff("before.png","after.png","diff.png")?
```

- **Views.** `--views four_angles --rulers` writes `views.png`. Use `--sheet PATH` to name it, `--at f8` to seek, and repeat `--target NAME` to isolate parts. `s.find_mesh("Shell")?` resolves a name in code. Front (X,Z), right (Y,Z) and top (X,Y) share a world scale. Orange marks zero. `six_angles` adds opposite orthos; `turntable --steps 24` is a perspective orbit. `--size` is per tile. Grids are composited only on orthographic tiles; perspective, hero, shadows and scene bounds stay clean. Use `--frames` separately for time sheets.
- **Frame.** Angles are radians, azimuth 0 looks from −Y, positive toward +X. Fit uses the evaluated vertices, the film aspect and the supplied lens in mm; fill is a fraction of the limiting dimension. It returns a Camera, which you install with `s.shot`. Project returns [pixel X, pixel Y, axial depth in metres], top-left origin. Depth ≤ 0 is behind or on the camera plane. Feed the entire triple to unproject.
- **Contact.** The fast `clearance` checks bounds. `clearance_exact` measures welded world triangles with the same BVH as spatial.clearance. Read `surface_distance` and witnesses `p_a`, `p_b` for the nearest surfaces. Negative `signed_distance` is a witnessed penetration, not a guaranteed minimum separating translation for concave geometry. Check `intersects` too: crossing open sheets may have zero depth. `overlaps` returns mesh IDs and contact per intersecting pair, excluding mere touch. Pass an empty object list for all visible meshes. `section(origin,normal)` returns world-space segments, excluding triangles lying entirely in the plane.
- **Diff every edit.** Inspect before, after and heatmap. `changed_pct` counts any changed pixel, including sampling noise. `bbox_2d` is inclusive [xmin,ymin,xmax,ymax] if `has_2d == 1`. RGB errors are measured on 0–1 display bytes, including alpha for translucent images. Check `mean_abs_diff`, `max_abs_diff`, `mse`, `psnr_db` (+∞ for equality) and `ssim` (8×8 luma windows, 1 for equality). `baku.image_diff(aPath,bPath,"heat.png")?` writes only the heatmap. Use equal-size images.
- **Geometry versus lighting.** `baku.visual_diff_scenes(s,0,s,8,f,"frames.png")?` compares two frames, or pass different scene handles for two revisions. If `has_3d == 1`, `bbox_3d` is [minX,minY,minZ,maxX,maxY,maxZ] in metres over changed world triangles. Retessellation counts. Lighting, texture and camera edits alone change pixels without moving triangles. Two PNGs cannot establish a 3D box.
- **Exposure.** `image_stats` returns unrounded mean, minimum, maximum and standard deviation of Rec.709-weighted display luma over black. `clipped_pct` counts luma ≥ 0.995; `is_blank == 1` flags a dark or flat result. Check [photo processing and multi-UV](materials.md) when the shape is right but the surface changes unexpectedly.

## Triage

| Symptom | First discriminating check |
|---|---|
| Cheap or toy-like | Compare feature sizes to a boot or hand. Check thickness, bores, fasteners, load path and contact shadows. Look for one repeated bevel size. |
| Faceted | Inspect the silhouette. Increase segments for a broken outline; use `.smooth(60.0)?` for a broken highlight. Keep real creases. |
| Plastic | Move a broad reflection. Check albedo versus data color spaces, normal strength, roughness breakup, metal exposure and coat. Remove liquid material overrides. |
| Flat | Switch off fill and ambient. Put the rim behind the moving edge. Check for a visible light panel or a horizon tangent. |
| Empty, black or magenta | Read the first native error. Check asset paths relative to the launch directory, active cut, aim, UVs and worker device. Disable one map at a time. |
| Floating or passing through | Measure exact signed clearance at the frame. Inspect a side view. For a jet, verify explicit collider registration, grid pitch and emitter clearance. |
| Rain reads as wire | Check `material: .None`. Compare streaks on/off, then shorten shutter, reduce width, or darken the background. Use a separate receiver. |
| Missing or corrupt sheet | Check available space and quota under `/dev/shm` on Linux or `TMPDIR` elsewhere. Render one still with the same device and frame before retrying. |

```sh
ba run my_shot.blood --session s01 --still contact.png --at f8 --samples 64 --device GPU
ba --session s01 render.contact_sheet --path check.png --frames '[3,7,8,11,15,20]' --columns 3 --device GPU
```

`s.frame(8)?` selects the sample for clearance and `s.lint()?`. Lint validates scene export, not lighting. After `s.render(film,"contact.png",8)?`, `baku.is_blank("contact.png")?` checks luminance and variance. A nonblank result can still be wrong. Inspect the still and every tile. For determinism, compare `11,3,11`. Raise samples only once timing, framing and material response are right.
