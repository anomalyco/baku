// vendor/_src/loaders-entry.js: what the engine needs besides three itself (bundled into vendor/three-loaders.min.js; `three` stays external)
export { GLTFLoader } from './package/examples/jsm/loaders/GLTFLoader.js';
export { KTX2Loader } from './package/examples/jsm/loaders/KTX2Loader.js';
export { MeshoptDecoder } from './package/examples/jsm/libs/meshopt_decoder.module.js';
export { mergeGeometries } from './package/examples/jsm/utils/BufferGeometryUtils.js';