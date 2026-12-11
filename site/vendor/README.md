# vendor/: third-party code the page loads. No CDN, no build step to serve.

| file | what | from |
|---|---|---|
| `three.webgpu.min.js` | three.js r187 for WebGPU: `three.webgpu.js` (the `WebGPURenderer`, node materials) and `three.tsl.js` (the shading language TSL, exported as `TSL`) with `three.core.js`, in one minified ES module | npm `three@0.187.0`, `build/` |
| `three-loaders.min.js` | `GLTFLoader`, `KTX2Loader`, `MeshoptDecoder`, `mergeGeometries` in one minified ES module; imports `./three.webgpu.min.js` | npm `three@0.187.0`, `examples/jsm/` |
| `basis/basis_transcoder.js`, `basis/basis_transcoder.wasm` | Basis Universal transcoder for KTX2 textures (loaded by `KTX2Loader` in a worker, the `.wasm` by fetch as an ArrayBuffer) | npm `three@0.187.0`, `examples/jsm/libs/basis/` |
| `LICENSE-three.txt`, `basis/README.md` | licences (three.js: MIT; Basis Universal: Apache-2.0; meshoptimizer: MIT) | |

No WebGL build of three is shipped (three's WebGPURenderer falls back to its own WebGL2 backend).
Rebuild: `bash vendor/build.sh` (downloads the npm tarball, bundles with `bun build`; needs the network once).