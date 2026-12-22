---
name: baku
description: Native agent-first 3D engine. Use `ba run` and `ba.shape` for modeling, PBR, decals, animation, GPU physics, rendering and media.
---

# Baku

Author 3D scenes in JS with `ba.shape` (alias `shape`) — Z-up, meters (`cm()`, `mm()`), degrees, sRGB `"#rrggbb"`. Run with `ba run`: native `ba-core`, atomic rollback, inline QA, OIDN on.

## Discovery (tiered)

```sh
ba guide --list               # List guide topics
ba guide shape                # Solids, freeform, ops, anchors & placement
ba guide sculpt               # Box-modeling, semi-sharp SubD, voxelRemesh & curve sculpting
ba guide materials            # 36 PBR presets, decals, studio, sky & framing
ba guide scene                # Groups, pivots, keyframes, physics, import & doc edits
ba guide qa                   # QA, clearances, contact sheets & BA1xx-BA5xx errors
ba guide run                  # `ba run` flags & examples
ba commands | ba search <q>   # Full CLI/MCP command index
ba describe <cmd> [--full]    # Command signature, schema & examples
```

## Quick start (single-command loop)

```js
// scene.js
const { rbox, cyl, studio, frame, doc, cm, mm } = ba.shape;
doc.clear();
const base = rbox(cm(32), cm(24), cm(3), { xy: cm(2), top: mm(5) }).z0(0).mat("walnut").put("Base");
cyl(cm(7), cm(14), { segs: 64 }).fillet("top_rim", mm(6), 6).on(base).mat("brushed_brass").put("Drum");
studio("product");
frame("all", { azimuth: 32, elevation: 20, fill: 0.82 });
```

```sh
ba run scene.js --preview --render check.png --device GPU
ba run scene.js --views four_angles --render sheet.png --spp 16 --device GPU
ba run scene.js --render final.png --spp 32 --size 960x960 --out model.glb --device GPU
```

## Key conventions

- **Zero trig:** Build solids bbox-centered, ground with `.z0(0)`, place with `.on(target)`, `.against(target, side)`, `.attach(anchor)`, `.at([x,y,z])`, `strut(pA, pB, r)`, and `stack(...)`. Aim cameras/lights with `look`.
- **Immutable values:** Every op returns a new `Shape` or `Mat` (auto-smooth 35 deg preserved). Only `.put(name)`, `.set(name)`, `.commit(name)`, and `doc.*` mutate the session.
- **Mirror vs flip:** `.mirror("x")` returns original + reflected copy; `.flip("x")` returns the reflected copy only.
- **sRGB-first PBR:** Pass `"#hex"` or sRGB `[r,g,b]` (use `linear(r,g,b)` only for linear light). Use `mat("preset", { roughness, coat, sss, aniso, anisoRot, dirt, pattern, bump, round })`.
- **Decals:** `.decal("logo.png", { face: "front", at: [0.5, 0.5], size: 0.05 })` (path confined to `--root`, scalar `size` preserves PNG aspect ratio).
- **Surgical live edits:** Pass `--session NAME` and use `doc.update(name, patch)`, `doc.replace`, `doc.cut`, `doc.add`, `doc.remove`, `group(..., { pivot })`, `key(...)`, and `turntable(frames)` without rebuilding unrelated parts.
- **Self-teaching errors:** Single-line `error[BAxxx]` with `got`, `help`, and `fix`. Check `qa` for `watertight`, `open`, `nonWatertight`, `floating`, `clearances`, `warnings`.

## Organic smooth-SDF, profile hulls, SubD & ortho rulers (`ba guide sculpt`)

- **1. Smooth-blended SDF & 2D silhouettes (primary organic workflow):** `sdf.profileHull({ front: [[x,z],...], side: [[y,z],...], top: [[x,y],...], k: 0.012, round: 0.004 })`, `sdf.ellipsoid(rx,ry,rz)`, `sdf.taperedCapsule(p0,p1,r0,r1)`, `sdf.spline(pts, radii)`, `sdf.rbox(w,d,h,r)`, `sdf.extrude2D(poly2d,depth,{plane,round})`, `sdf.mesh(shape)` — chain `.at()`, `.rot()`, `.scale()`, `.mirrorX(k)`, `.planeCut(pt, outwardNormal, k, { mirrorX })` (cuts `(p-pt)·n > 0`), `.smoothUnion(b, k)`, `.smoothDiff(b, k)`, `.smoothIntersect(b, k)` → `.toMesh(voxelSize, { smooth, adaptivity })`.
- **2. Coordinate-ruler contact sheets:** `studio("clay", { rulers: true })` overlays labeled meter `(X, Z)` and `(Y, Z)` rulers/grids onto Front & Side contact-sheet views (keeping 3/4 hero clean!) so you read exact coordinates in 1–2 turns instead of guessing.
- **3. Box-model SubD & finishing touch-up:** `.loopCut(ax,pos)`, `.extrudeFaces(sel,d,{scale,inset})`, `.insetFaces(sel,t)`, `.bevelEdges(sel,w)`, `.mirrorX()`, `.crease(edgeSel,0..1)`, `.subdiv(levels)`, `.voxelRemesh(size)`, and optional `.sculpt([...])`.

## Other capabilities

| Area | Commands |
| --- | --- |
| Textures & bake | `ba texture`, `ba bake`, `ba bake.maps`, `ba bake.physics` |
| Physics (native) | `cloth()`, `fluid()`, `rigid()`, `ba.cloth/fluid/rigid.solve` (GPU, in `ba run`) |
| Shaders & rig | `mat.graph(n=>...)` (`guide shaders`), `rig()`/`.skin()`/`.ik()` (`guide rig`) |
| Import / sky / DOF | `--in file.{blend,glb,obj,stl}`, `doc.import()`, `sky("nishita")`, `dof` |
| Video & audio | `ba edit` (PNG/audio to MP4) |
| Farm & jobs | `ba farm`, `ba worker`, `ba status`, `ba job.wait` |
| QA & diff | `render.contact_sheet`, `image.diff/stats`, `scene.lint/overlaps`, `spatial.clearance/section`, `mesh.compare`, `snapshot.save/diff/restore`, `camera.fit/project` |
| MCP | `ba mcp` (4 tools: `ba_run`, `ba_call`, `ba_guide`, `ba_status`, 2.3 KB; attaches PNGs) |
| Legacy | `ba guide "bpy to JS"` (`--legacy-blender`) |