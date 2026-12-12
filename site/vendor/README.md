# vendor/: third-party code the page loads. No CDN.

| file | what | from |
|---|---|---|
| `three.webgpu.min.js` | three.js r187 for WebGPU: the `WebGPURenderer`, node materials and the shading language TSL (exported as `TSL`), in one minified ES module. Used by the source tree; `tools/build.sh` replaces it in `dist/` with a smaller bundle of only what the site uses (`tools/site-three.js`). It runs on WebGPU and on WebGL2. | npm `three@0.187.0` |
| `meshopt.js` | the meshoptimizer decoder for the geometry in `assets/runtime/` | npm `meshoptimizer@1.3.0`, `meshopt_decoder.mjs` |
| `LICENSE-three.txt`, `LICENSE-meshopt.txt` | licences (both MIT) | |

Rebuild: `bash vendor/build.sh` (downloads the npm tarballs and bundles with `bun build`; needs the network).