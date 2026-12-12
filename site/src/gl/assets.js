// Each model is joined and packed into assets/runtime/ at build time. Only the renderer
// and a single meshopt decoder are needed at runtime; images use browser WebP.
import { MeshoptDecoder } from '../../vendor/meshopt.js';
import { THREE } from './tsl.js';

const base = new URL('../../assets/runtime/', import.meta.url);

async function geometry(key) {
  const res = await fetch(new URL(key + '.bin', base));
  if (!res.ok) throw Error(`${key}: HTTP ${res.status}`);
  const raw = await new Response(res.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  await MeshoptDecoder.ready;
  const size = new DataView(raw).getUint32(0, true);
  const metadata = JSON.parse(new TextDecoder().decode(new Uint8Array(raw, 4, size)));
  let cursor = size + 4;
  const result = {};
  for (const [name, record] of Object.entries(metadata)) {
    const g = new THREE.BufferGeometry();
    for (const {key, count, stride, morph, exp, bytes} of record.arrays) {
      const input = new Uint8Array(raw, cursor, bytes);
      cursor += bytes;
      if (key === 'index') {
        const index = stride === 2 ? new Uint16Array(count) : new Uint32Array(count);
        MeshoptDecoder.decodeIndexBuffer(new Uint8Array(index.buffer), count, stride, input);
        g.setIndex(new THREE.BufferAttribute(index, 1));
      } else {
        const data = new Float32Array(count * stride / 4);
        MeshoptDecoder.decodeVertexBuffer(new Uint8Array(data.buffer), count, stride, input, exp ? 'EXPONENTIAL' : undefined);
        const attr = new THREE.BufferAttribute(data, stride / 4);
        if (morph) (g.morphAttributes[key] ??= []).push(attr);
        else g.setAttribute(key, attr);
      }
    }
    g.morphTargetsRelative = true;
    g.userData.targetNames = record.names;
    g.boundingBox = new THREE.Box3(new THREE.Vector3().fromArray(record.min), new THREE.Vector3().fromArray(record.max));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3().fromArray(record.center), record.radius);
    result[name] = g;
  }
  return result;
}

export function makeLoader() {
  const status = {loaded:[], missing:[], done:false};
  const textures = new Map();
  async function image(name) {
    const tex = await new THREE.TextureLoader().loadAsync(new URL(name + '.webp', base).href);
    tex.flipY = false;
    tex.colorSpace = THREE.SRGBColorSpace;
    textures.set(name, tex);
  }
  async function load(key) {
    try {
      const maps = key === 'mushroom' ? ['spots'] : key === 'props' ? ['props_atlas','screen'] : key === 'lamp' ? ['lamp_cap'] : [];
      const [group] = await Promise.all([geometry(key), ...maps.map(image)]);
      status.loaded.push(key);
      return group;
    } catch (e) {
      status.missing.push(`${key}: ${e.message}`);
      return null;
    }
  }
  return {status, load, textures, dispose() { for (const tex of textures.values()) tex.dispose(); }};
}
