---
name: baku
description: Native agent-first 3D engine. Use `ba run` and the unified `ba.shape` JS API for solid modeling, PBR materials, decals, animation, physics, GPU rendering and media editing.
---

# Baku

Author 3D scenes in native JavaScript using the unified `ba.shape` API (global alias `shape`, plus `ba.mat`, `ba.studio`, `ba.camera.frame`) — Z-up, meters (`cm()`, `mm()`), degrees, sRGB colors (`"#rrggbb"`). Execute in one command with `ba run`: strictly native (`ba-core`), atomic rollback on throw, inline spatial QA, and OpenImageDenoise enabled by default.

## Discovery (tiered)

```sh
ba guide --list               # List all `ba.shape` guide topics
ba guide shape                # Unified solids, freeform, ops, anchors & placement (~4.6 KB)
ba guide materials            # 36 sRGB PBR presets, modifiers, decals, studio & framing
ba guide scene                # Groups, pivots, instancing, keyframes, turntable & doc edits
ba guide qa                   # Inline QA, clearances, contact sheets & BA1xx-BA5xx errors
ba guide run                  # All `ba run` flags & examples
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
- **Self-teaching errors:** Every failure prints single-line `error[BAxxx]` with `got`, fuzzy-matched `help`, and a copy-pasteable `fix`. Inspect the returned `qa` object for `watertight`, `open`, `nonWatertight`, `floating`, `clearances`, and `warnings`.

## Other capabilities

| Area | Commands |
| --- | --- |
| Textures & baking | `ba texture extract \| delight \| project`, `ba bake`, `ba bake.maps`, `ba bake.physics` |
| Physics solvers | `ba fluid`, `ba rigid`, `ba cloth`, `ba softbody` |
| Video & audio edit | `ba edit` (conform PNG sequences + audio to MP4) |
| Render farm & status | `ba farm`, `ba worker`, `ba status`, `ba tasks`, `ba job.wait` |
| Legacy scripting | `ba guide "bpy to JS"` (use `--legacy-blender` only for legacy `.blend` workflows) |