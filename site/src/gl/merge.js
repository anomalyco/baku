// src/gl/merge.js - many small meshes of a GLB become ONE geometry (one draw call): everything under a node, each part's material baked into
// vertex data, so one cheap material can draw the whole thing.
//   position, normal, uv   in the root's space (each mesh's own transform applied)
//   color                  the part's base colour, as sRGB display values
//   aux                    x = 1: the colour comes from the texture (the atlas) at uv; y = 1: polished metal; z = how much it glows (emissive)
//   extra attributes       copied by name when every part has them (uv1, uv2, _glow)
//   morph targets          kept (relative), when every part has the same ones; the names are in geometry.userData.targetNames
import { THREE } from './tsl.js';

const srgb = (c) => { const f = (x) => (x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055); return [f(c.r), f(c.g), f(c.b)]; };

export function bake(root, { skip = null, only = null, extras = [], colorOf = null } = {}) {
  root.updateMatrixWorld(true); const inv = new THREE.Matrix4().copy(root.matrixWorld).invert();
  const parts = []; root.traverse((o) => { if (!o.isMesh) return; let p = o, skipped = false, inOnly = !only; while (p && p !== root.parent) { if (skip && skip(p)) skipped = true; if (only && only(p)) inOnly = true; p = p.parent; } if (!skipped && inOnly) parts.push(o); });
  if (!parts.length) return null;
  let nv = 0, ni = 0; for (const m of parts) { nv += m.geometry.attributes.position.count; ni += m.geometry.index ? m.geometry.index.count : m.geometry.attributes.position.count; }
  const pos = new Float32Array(nv * 3), nrm = new Float32Array(nv * 3), uv = new Float32Array(nv * 2), col = new Float32Array(nv * 3), aux = new Float32Array(nv * 3), idx = nv > 65535 ? new Uint32Array(ni) : new Uint16Array(ni);
  const ex = extras.filter((n) => parts.every((m) => m.geometry.attributes[n])).map((n) => ({ n, size: parts[0].geometry.attributes[n].itemSize, a: new Float32Array(nv * parts[0].geometry.attributes[n].itemSize) }));
  const names = parts[0].morphTargetDictionary ? Object.keys(parts[0].morphTargetDictionary).sort((a, b) => parts[0].morphTargetDictionary[a] - parts[0].morphTargetDictionary[b]) : [];
  const morphOk = names.length > 0 && parts.every((m) => m.morphTargetDictionary && names.every((n) => m.morphTargetDictionary[n] !== undefined) && m.geometry.morphAttributes.position);
  const mp = morphOk ? names.map(() => new Float32Array(nv * 3)) : [], mn = morphOk && parts.every((m) => m.geometry.morphAttributes.normal) ? names.map(() => new Float32Array(nv * 3)) : [];
  const v = new THREE.Vector3(), M = new THREE.Matrix4(), N = new THREE.Matrix3(), L = new THREE.Matrix3(); let vo = 0, io = 0; const texes = new Set();
  for (const m of parts) { const g = m.geometry, P = g.attributes.position, Nn = g.attributes.normal, Uv = g.attributes.uv, n = P.count; const mat = Array.isArray(m.material) ? m.material[0] : m.material;
    M.multiplyMatrices(inv, m.matrixWorld); N.getNormalMatrix(M); L.setFromMatrix4(M);
    const c = colorOf ? colorOf(mat, m) : null; const rgb = c || srgb(mat.color || new THREE.Color(1, 1, 1)); const hasTex = !!mat.map; if (hasTex) texes.add(mat.map);
    const metal = (mat.metalness || 0) > 0.5 ? 1 : 0; const glow = mat.emissive && (mat.emissive.r + mat.emissive.g + mat.emissive.b) > 0.01 ? Math.min(2, mat.emissiveIntensity ?? 1) : 0;
    for (let i = 0; i < n; i++) { v.fromBufferAttribute(P, i).applyMatrix4(M); pos.set([v.x, v.y, v.z], (vo + i) * 3);
      if (Nn) { v.fromBufferAttribute(Nn, i).applyMatrix3(N).normalize(); nrm.set([v.x, v.y, v.z], (vo + i) * 3); }
      if (Uv) uv.set([Uv.getX(i), Uv.getY(i)], (vo + i) * 2);
      col.set(hasTex ? [1, 1, 1] : rgb, (vo + i) * 3); aux.set([hasTex ? 1 : 0, metal, glow], (vo + i) * 3);
      for (const e of ex) { const A = g.attributes[e.n]; for (let k = 0; k < e.size; k++) e.a[(vo + i) * e.size + k] = A.getComponent(i, k); } }
    if (morphOk) names.forEach((name, t) => { const k = m.morphTargetDictionary[name]; const A = g.morphAttributes.position[k], B = mn.length ? g.morphAttributes.normal[k] : null;
      for (let i = 0; i < n; i++) { v.fromBufferAttribute(A, i).applyMatrix3(L); mp[t].set([v.x, v.y, v.z], (vo + i) * 3); if (B) { v.fromBufferAttribute(B, i).applyMatrix3(N); mn[t].set([v.x, v.y, v.z], (vo + i) * 3); } } });
    if (g.index) { const I = g.index; for (let i = 0; i < I.count; i++) idx[io + i] = I.getX(i) + vo; io += I.count; } else { for (let i = 0; i < n; i++) idx[io + i] = vo + i; io += n; }
    vo += n; }
  const out = new THREE.BufferGeometry(); out.setAttribute('position', new THREE.BufferAttribute(pos, 3)); out.setAttribute('normal', new THREE.BufferAttribute(nrm, 3)); out.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  out.setAttribute('color', new THREE.BufferAttribute(col, 3)); out.setAttribute('aux', new THREE.BufferAttribute(aux, 3)); for (const e of ex) out.setAttribute(e.n, new THREE.BufferAttribute(e.a, e.size));
  out.setIndex(new THREE.BufferAttribute(idx, 1));
  if (morphOk) { out.morphAttributes.position = mp.map((a) => new THREE.BufferAttribute(a, 3)); if (mn.length) out.morphAttributes.normal = mn.map((a) => new THREE.BufferAttribute(a, 3)); out.morphTargetsRelative = true; out.userData.targetNames = names; }
  out.userData.map = [...texes][0] || null; out.computeBoundingSphere(); out.computeBoundingBox();
  return out;
}
// a mesh for a baked geometry, with its morph targets named as in the file
export function meshOf(geo, material, Cls = THREE.Mesh, ...rest) { const m = new Cls(geo, material, ...rest); if (geo.userData.targetNames) { m.morphTargetInfluences = geo.userData.targetNames.map(() => 0); m.morphTargetDictionary = Object.fromEntries(geo.userData.targetNames.map((n, i) => [n, i])); } return m; }