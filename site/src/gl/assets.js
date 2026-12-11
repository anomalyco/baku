// src/gl/assets.js - the packed GLBs under assets/ (meshopt geometry, KTX2 textures).
//   cube.glb      needed before the first picture: without it init() rejects (the page then shows a still)
//   props.glb, shrooms.glb, lamp.glb    stream in after the first picture; a file that is missing or fails is simply not there (the page runs
//                 without any one of them)
import { THREE } from './tsl.js';

const BASE = new URL('../../assets/', import.meta.url);
export const FILES = { cube: 'cube.glb', props: 'props.glb', shrooms: 'shrooms.glb', lamp: 'lamp.glb' };

export function makeLoader(renderer) {
  const status = { loaded: [], missing: [], done: false }; let loaderP = null;
  const getLoader = () => (loaderP ??= import('../../vendor/three-loaders.min.js').then(({ GLTFLoader, KTX2Loader, MeshoptDecoder }) => {
    const ktx2 = new KTX2Loader().setTranscoderPath(new URL('../../vendor/basis/', import.meta.url).href).detectSupport(renderer);
    return new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).setKTX2Loader(ktx2); }));
  async function load(key) { const rel = FILES[key];
    try { const gltf = await (await getLoader()).loadAsync(new URL(rel, BASE).href); status.loaded.push(rel); return gltf.scene; } catch (e) { status.missing.push(rel + ': ' + String(e && e.message || e).slice(0, 120)); return null; } }
  void THREE;
  return { load, status, warm: getLoader };
}