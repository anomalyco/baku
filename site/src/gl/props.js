// src/gl/props.js - the flying props (assets/props.glb): tv, alarm_clock, clock, floppy,
// mug, keyboard. Each prop is baked into one mesh (one draw call) with one cheap material for all of them: flat colours or the atlas,
// one wrapped light, polished metal by formula (no environment map), the tube's fog. Separate only: the TV's screen (its own texture: the real
// code), the alarm clock's three hands (they run backwards). The clock keeps its morph targets droop / wave.
//   hero    they circle far behind the cube, small, about one turn a minute, two or three in the picture at a time, tilting a few degrees away
//           from the pointer
//   dive    each hangs at its own place in the tube and the lens passes it, close, one after the other, while it tumbles slowly; the clock
//           droops as it goes by
import { THREE, T, U, PAL, finish, fogged, lit, chrome, worldNormal } from './tsl.js';
import { bake, meshOf } from './merge.js';
const { Fn, vec3, vec4, float, uv, attribute, texture, mix, select, sRGBTransferOETF } = T;

export const PROP_NAMES = ['tv', 'alarm_clock', 'clock', 'floppy', 'mug', 'keyboard'];
const SIZE = { tv: 1.35, alarm_clock: 0.9, clock: 1.0, floppy: 0.8, mug: 0.75, keyboard: 1.3 };       // largest dimension in the picture's metres
const MOMENTS = [0.492, 0.532, 0.572, 0.612, 0.652, 0.692];                                         // when the lens passes each (progress)

export function makeProps({ few = false } = {}) {
  const group = new THREE.Group(); group.name = 'props'; const items = []; const mats = [];
  const material = (map, name) => { const m = new THREE.MeshBasicNodeMaterial(); m.fog = false;
    m.fragmentNode = Fn(() => { const col = attribute('color', 'vec3'), aux = attribute('aux', 'vec3'); const n = worldNormal();
      let base = map ? select(aux.x.greaterThan(0.5), sRGBTransferOETF(texture(map, uv()).rgb), col) : col;
      if (name === 'mug') {
        const glaze = mix(PAL.MAG_A, PAL.CREAM, T.smoothstep(0.52, 0.78, base.g));
        base = select(aux.x.greaterThan(0.5), glaze, vec3(107/255, 74/255, 58/255));
      }
      const c = mix(lit(base, n), chrome(base, n), aux.y).add(base.mul(aux.z).mul(0.6));
      return vec4(finish(mix(fogged(c), PAL.CREAM, U.haze)), 1.0); })(); mats.push(m); return m; };
  const screenMaterial = (map) => { const m = new THREE.MeshBasicNodeMaterial(); m.fog = false;
    m.fragmentNode = Fn(() => vec4(finish(mix(fogged(sRGBTransferOETF(texture(map, uv()).rgb).mul(1.05).add(PAL.INK.mul(0.5))), PAL.CREAM, U.haze)), 1.0))(); mats.push(m); return m; };
  // the whole file: one node per prop, all at the origin
  function setAll(root) { root.updateMatrixWorld(true);
    PROP_NAMES.forEach((name, i) => { if (few && (name === 'keyboard' || name === 'floppy')) return; const node = root.getObjectByName(name); if (!node) return;
      const isHand = (o) => /_hand_/.test(o.name) && name === 'alarm_clock', isScreen = (o) => o.name === 'tv_screen' || /^tv_screen/.test(o.name);
      const geo = bake(node, { skip: (o) => isHand(o) || isScreen(o) }); if (!geo) return;
      const box = geo.boundingBox, size = box.getSize(new THREE.Vector3()), mid = box.getCenter(new THREE.Vector3()); const k = SIZE[name] / Math.max(size.x, size.y, size.z, 1e-6);
      const holder = new THREE.Group(); holder.name = 'prop_' + name; const inner = new THREE.Group(); inner.scale.setScalar(k); inner.position.copy(mid).multiplyScalar(-k); holder.add(inner);
      const mat = material(geo.userData.map, name); const body = meshOf(geo, mat); body.name = name; inner.add(body);
      const it = { name, i, holder, body, hands: [], spin: new THREE.Vector3(0.3 + 0.2 * ((i * 7) % 3), 0.5 - 0.15 * (i % 4), 0.2 + 0.1 * ((i * 5) % 3)), rot0: new THREE.Euler(i * 1.3, i * 2.1, i * 0.7), radius: 0.75 * SIZE[name] };
      node.updateWorldMatrix(true, false); const toNode = new THREE.Matrix4().copy(node.matrixWorld).invert();
      node.traverse((o) => { if (o === node) return;
        if (isScreen(o) && (o.isMesh || o.children.length)) { let emap = null; o.traverse((x) => { if (x.isMesh) emap = emap || x.material.emissiveMap || x.material.map; }); const g = bake(o, {}); if (g && emap) { const s = new THREE.Mesh(g, screenMaterial(emap)); s.applyMatrix4(new THREE.Matrix4().multiplyMatrices(toNode, o.matrixWorld)); inner.add(s); } }
        if (isHand(o) && /^alarm_hand_[hms]$/.test(o.name)) { const g = bake(o, {}); if (g) { const h = new THREE.Mesh(g, mat); h.applyMatrix4(new THREE.Matrix4().multiplyMatrices(toNode, o.matrixWorld)); h.userData.z0 = h.rotation.z; h.userData.rate = o.name.endsWith('_s') ? 2.2 : o.name.endsWith('_m') ? 0.9 : 0.25; inner.add(h); it.hands.push(h); } } });
      body.geometry.boundingSphere.radius *= 1.6;               // (the clock's morphs reach out of its rest shape)
      group.add(holder); items.push(it); }); }
  const e = new THREE.Euler();
  // Shallow orbits in camera space keep the moving props in the margins.
  function updateHero(t, p, pointer, camera, phone) {
    const h = 2 * Math.tan(camera.fov * Math.PI / 360) * 48;
    const slots = phone ? [0, 1] : [0, 1, 4];
    for (const it of items) {
      const slot = slots.indexOf(it.i);
      it.holder.visible = slot >= 0;
      if (slot < 0) continue;
      const a = Math.PI * 2 * t / 60 + slot * 2.1;
      const x = phone ? (slot ? 0.38 : -0.38) + 0.028 * Math.cos(a)
        : [-0.32, 0.29, 0.39][slot] + 0.058 * Math.cos(a);
      const y = phone ? 0.29 + 0.105 * Math.sin(a) : [0.2, 0.29, 0.04][slot] + 0.092 * Math.sin(a);
      it.holder.position.set(x * h * camera.aspect, y * h, -48).applyMatrix4(camera.matrixWorld);
      it.holder.scale.setScalar(h * (phone ? 0.052 * camera.aspect / 0.65 : 0.075));
      e.set(0.14 + 0.12 * Math.cos(a) + pointer.y * 0.07, 0.42 * Math.sin(a) - pointer.x * 0.07, 0.35 * Math.sin(2*a + 1));
      it.holder.quaternion.setFromEuler(e).premultiply(camera.quaternion);
      animate(it, t, 0);
    }
  }
  // DIVE: zOf(p) is where the lens is on the tube's axis at progress p; each prop hangs where the lens is at its own moment
  function updateTunnel(t, p, zOf) { const camZ = zOf(p);
    for (const it of items) { const k = it.i; const z = zOf(MOMENTS[k]) - 0.4; const ang = 0.5 + k * 2.4; const rad = 1.5 + 0.3 * ((k * 3) % 2);
      const dz = camZ - z;                                      // > 0: ahead of the lens
      it.holder.visible = dz > -2.0 && dz < 40; if (!it.holder.visible) continue;
      it.holder.position.set(Math.cos(ang) * rad, Math.sin(ang) * rad * 0.8, z); it.holder.scale.setScalar(1.1);
      const turn = t * 0.22 + dz * 0.11; e.set(it.rot0.x + turn * it.spin.x, it.rot0.y + turn * it.spin.y, it.rot0.z + turn * it.spin.z); if (it.name === 'mug') e.set(0.12 + 0.14 * Math.sin(turn), 0.5 * Math.cos(turn), 0.46 * Math.sin(turn));
      it.holder.quaternion.setFromEuler(e);
      animate(it, t, 1 - THREE.MathUtils.smoothstep(Math.abs(dz), 1.5, 9)); } }
  function animate(it, t, near) {
    for (const h of it.hands) h.rotation.z = h.userData.z0 + t * h.userData.rate;                    // a positive turn about +Z: backwards
    const d = it.body.morphTargetDictionary; if (d) { const f = it.body.morphTargetInfluences; if (d.droop !== undefined) f[d.droop] = 0.12 + 0.88 * near; if (d.wave !== undefined) f[d.wave] = 0.12 + 0.1 * Math.sin(t * 0.9); } }
  function dispose() { group.traverse((o) => { if (o.isMesh) o.geometry.dispose(); }); mats.forEach((m) => m.dispose()); }
  return { group, items, setAll, updateHero, updateTunnel, dispose };
}
