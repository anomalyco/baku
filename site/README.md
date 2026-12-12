# Baku website

The Baku landing page: one static HTML page over a three.js r187 scene written in TSL. It runs on WebGPU, or on WebGL2 where WebGPU is missing, and the page is complete without JavaScript. No framework, and no build step is needed to preview it.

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
bash tools/build.sh             # needs bun; installs tools/node_modules (three) once, writes dist/
node tools/serve.mjs --root dist --gzip
```

`tools/build.sh` checks that `index.html` matches `src/content.js`, bundles and minifies `src/ui/app.js` and `src/gl/main.js` into `dist/build/`, bundles only the parts of three.js the site uses (`tools/site-three.js`), and copies only the files the page loads. Set `SITE_ORIGIN=https://…` to make the `og:image` link absolute for link previews. Deploy `dist/` to any static host.

## Layout

| path | what |
|---|---|
| `index.html` | the page, its CSS inline |
| `favicon.*`, `apple-touch-icon.png`, `icon-*.png`, `manifest.json`, `og-image.png` | icons, web manifest and the link-preview image (mark A) |
| `src/content.js`, `src/ui/` | strings, page behaviour, the bake script |
| `src/gl/` | the scene: the 3D mushroom (mark A), tunnel and optical-printer pass, props, wall mushrooms, lamp, backgrounds |
| `assets/runtime/` | the models, joined and packed at build time: gzipped meshopt geometry (`*.bin`) and WebP textures. The source models and the packer are not part of this repository. |
| `fallback/*.webp` | stills for the page without the 3D scene |
| `fonts/` | Space Grotesk and JetBrains Mono subsets (SIL Open Font License, `OFL-*.txt`); `build.sh` remakes them |
| `brand/` | the Baku lockup (inlined by the bake script) and the Anomaly wordmark |
| `vendor/` | three.js r187 and the meshoptimizer decoder (MIT); `build.sh` remakes them from npm |
| `tools/` | `serve.mjs` (local static server), `build.sh` (writes `dist/`), `site-three.js` (the site-only three.js bundle) |