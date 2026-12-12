// src/gl/shrooms.js - fly agarics on the tube's wall (assets/runtime/shrooms.bin), in the brand colours.
// Each of the three variants is baked into one geometry and drawn INSTANCED (three draw calls for all of them), each instance with its
// own morph weights: `grow` rises as the lens comes near, `breathe` swings (the cap spreads, the stem stretches); the glowing margin and gills
// pulse with it. Only the mushrooms near the lens are drawn.
import { THREE, T, U, PAL, finish, fogged, lit, worldNormal } from './tsl.js';
import { meshOf } from './merge.js';
import { TUNNEL } from './background.js';
import { diveInk, spill } from './process.js';
const { Fn, uniform, vec4, float, attribute, max, mix } = T;

export function makeShrooms({ count = 54 } = {}) {
  const group = new THREE.Group(); group.name = 'shrooms'; const u = { glow: uniform(1) }; const sets = [];
  // places on the wall: between the portals, in a loose scatter all round
  let seed = 7; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }; const inst = [];
  for (let i = 0; i < count; i++) { let z; do { z = -3 - rnd() * (TUNNEL.L - 7); } while (TUNNEL.rings.some((r) => Math.abs(z - r) < 1.0));
    inst.push({ k: i % 3, z, a: rnd() * Math.PI * 2, s: [0.85, 1.15, 1.4][i % 3] * (0.8 + rnd() * 0.5), spin: rnd() * 6.28, ph: rnd() * 6.28, lean: (rnd() - 0.5) * 0.5 }); }
  inst.sort((a, b) => b.z - a.z);                                // in the order the lens meets them
  const mat = new THREE.MeshBasicNodeMaterial(); mat.fog = false;
  mat.fragmentNode = Fn(() => { const col = attribute('color', 'vec3'), aux = attribute('aux', 'vec3'), g = attribute('_glow', 'float');
    const ink = attribute('pink', 'float').mul(3.14159);
    const phase = ink.add(T.positionWorld.z.mul(0.29)).add(U.time.mul(0.51));
    const cap = diveInk(phase);
    const n = worldNormal();
    const tint = T.select(col.g.lessThan(0.38).or(col.r.lessThan(0.38)), cap, col);
    const glow = max(g, aux.z.mul(0.6)).mul(u.glow);
    const surface = lit(tint, n).mul(1.13).add(cap.mul(glow).mul(0.34));
    const color = spill(surface, n, phase.add(2.4));
    return vec4(finish(fogged(color)), 1.0); })();
  function setAll(root) {
    ['shroom_a', 'shroom_b', 'shroom_c'].forEach((name, k) => { const geo = root[name];
      if (!geo.attributes._glow) geo.setAttribute('_glow', new THREE.BufferAttribute(new Float32Array(geo.attributes.position.count), 1));
      const mine = inst.filter((x) => x.k === k); const pink = new THREE.InstancedBufferAttribute(new Float32Array(mine.length), 1);
      geo.setAttribute('pink', pink);
      mine.forEach((item, i) => { item.pink = (i + k) % 2; });
      const im = meshOf(geo, mat, THREE.InstancedMesh, Math.max(2, mine.length)); im.name = name; im.frustumCulled = false;
      // (the per-instance morph weights live in a small float texture: one row an instance, [base, grow, breathe])
      const d = im.morphTargetDictionary || {}; const dummy = { morphTargetInfluences: [0, 0] }; for (let j = 0; j < im.count; j++) im.setMorphAt(j, dummy);
      // (three r187 updates a uniform array of the mesh's own weights even when it reads the per-instance texture, and fails on it: the
      // instanced mesh therefore carries no weights of its own)
      im.morphTargetInfluences = null;
      sets.push({ im, pink, mine, gi: d.grow ?? 0, bi: d.breathe ?? 1, data: im.morphTexture.image.data, len: 3 }); im.count = 0; im.visible = false; group.add(im); }); }
  const ZERO = new THREE.Matrix4().makeScale(0, 0, 0);
  const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), Q2 = new THREE.Quaternion(), S = new THREE.Vector3(), P = new THREE.Vector3(), Y = new THREE.Vector3(0, 1, 0), UP = new THREE.Vector3();
  function update(t, camZ) { u.glow.value = 0.72 + 0.28 * Math.sin(t * 1.25);
    for (const s of sets) { let n = 0;
      for (let j = 0; j < s.mine.length; j++) { const it = s.mine[j]; const d = camZ - it.z; if (d < -1.5) continue; if (d > 22) break;                  // behind the lens, or still too far to see
        const g0 = 1 - THREE.MathUtils.smoothstep(d, 8, 26), grow = 1.06 * (1 - Math.pow(1 - g0, 3)), breathe = grow * (0.5 + 0.5 * Math.sin(t * 1.25 + it.ph));
        UP.set(-Math.cos(it.a), -Math.sin(it.a), it.lean + 0.24 * Math.sin(t * 0.86 + it.ph)).normalize(); Q.setFromUnitVectors(Y, UP); Q2.setFromAxisAngle(Y, it.spin); Q.multiply(Q2);
        P.set(Math.cos(it.a) * (TUNNEL.R - 0.03), Math.sin(it.a) * (TUNNEL.R - 0.03), it.z); const sway = Math.sin(it.ph + t * 1.22);
        S.set(1 + 0.18 * sway, 1.10 - 0.2 * sway, 1 + 0.18 * sway).multiplyScalar(it.s); M.compose(P, Q, S); s.im.setMatrixAt(n, M); s.pink.setX(n, it.pink);
        const o = n * s.len; s.data[o] = 1; s.data[o + 1 + s.gi] = grow; s.data[o + 1 + s.bi] = breathe; n++; }
      // (three reads the per-instance weights only when a mesh has at least two instances: a lone mushroom gets an unseen second one)
      if (n === 1) { s.im.setMatrixAt(1, ZERO); n = 2; }
      s.im.count = n; s.im.visible = n > 0; if (n) { s.pink.needsUpdate = true; s.im.instanceMatrix.needsUpdate = true; s.im.morphTexture.needsUpdate = true; } } }
  function dispose() { for (const s of sets) { s.im.geometry.dispose(); s.im.dispose(); } mat.dispose(); }
  return { group, setAll, update, dispose };
}
