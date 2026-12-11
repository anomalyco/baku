# Baku website

The Baku landing page: one static HTML page over a WebGPU scene (three.js r187 with TSL), with the same scene on WebGL2 where WebGPU is missing and a still page without JavaScript. No framework and no build step is needed to preview it.

## Preview

```sh
cd site
node tools/serve.mjs            # http://127.0.0.1:8093/
```

Open the address in a browser. Use `127.0.0.1` or `localhost`: WebGPU needs a secure context, so over a plain `http://` LAN address the page runs on WebGL2. Any static server on this folder works too.

Switches in the address:

- `?backend=webgl2`: force the WebGL2 backend.
- `?still`: the static layout, without the 3D scene.
- `?engine=stub`: a 2D stand-in for the engine (`src/ui/stub-engine.js`), no GPU needed; only in the source tree, not in `dist/`.

## Edit

- Every string and link of the page is in `src/content.js`. After changing it, run `bun src/ui/bake.js` (or `node src/ui/bake.js`) to write the strings into `index.html`, so the page is complete without JavaScript. `--check` only reports whether `index.html` is up to date.
- `src/ui/app.js` is the page's behaviour (scroll, install pill, fallbacks); `src/gl/` is the 3D scene.

## Build

```sh
cd site
bash tools/build.sh             # needs bun; writes dist/
node tools/serve.mjs --root dist --gzip
```

`tools/build.sh` checks that `index.html` matches `src/content.js`, bundles and minifies `src/ui/app.js` and `src/gl/main.js` into `dist/build/`, and copies only the files the page loads. Deploy `dist/` to any static host; serve `.wasm` and `.glb` with compression for the best first load.

## Layout

| path | what |
|---|---|
| `index.html` | the page, its CSS inline |
| `src/content.js`, `src/ui/` | strings, page behaviour, the bake script |
| `src/gl/` | the scene: cube, tunnel, props, mushrooms, lamp, backgrounds |
| `assets/*.glb` | packed models: meshopt geometry, KTX2 (Basis) textures; `manifest.json` lists their nodes, morph targets and sizes. The unpacked source models are not part of this repository. |
| `fallback/*.webp` | stills for reduced motion and for the page without JavaScript |
| `fonts/` | Space Grotesk and JetBrains Mono subsets (SIL Open Font License, `OFL-*.txt`); `build.sh` remakes them |
| `brand/` | the Baku mark, lockups and app icon (SVG), the Anomaly wordmark |
| `vendor/` | three.js r187, its loaders and the Basis transcoder (MIT / Apache-2.0); `build.sh` remakes them from npm |
| `tools/` | `serve.mjs` (local static server), `build.sh` (writes `dist/`) |