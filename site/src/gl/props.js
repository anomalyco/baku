// Each prop is one baked mesh including the TV screen and alarm hands.
// UVs and the real code on the screen are preserved from the source model.
import { THREE, T, U, PAL, finish, fogged, lit, chrome, worldNormal } from './tsl.js';
import { spill } from './process.js';
import { meshOf } from './merge.js';
const { Fn, vec3, vec4, float, uv, attribute, texture, mix, select, sRGBTransferOETF } = T;

export const PROP_NAMES = ['tv', 'alarm_clock', 'clock', 'floppy', 'mug', 'keyboard'];
const SIZE = { tv: 1.35, alarm_clock: 0.9, clock: 1.0, floppy: 0.8, mug: 0.75, keyboard: 1.3 };       // largest dimension in the picture's metres
const MOMENTS = [0.492, 0.532, 0.572, 0.612, 0.652, 0.692];                                         // when the lens passes each (progress)

export function makeProps() {
  const group = new THREE.Group(); group.name = 'props'; const items = []; const mats = [];
  const material = (map, name, screen) => { const m = new THREE.MeshBasicNodeMaterial(); m.fog = false;
    if (name === 'alarm_clock') m.positionNode = Fn(() => {
      const p = T.positionLocal;
      const angle = T.min(attribute('aux','vec3').z, 0).mul(U.time).negate();
      const c = T.cos(angle), s = T.sin(angle);
      return vec3(c.mul(p.x).sub(s.mul(p.y)), s.mul(p.x).add(c.mul(p.y)), p.z);
    })();
    m.fragmentNode = Fn(() => { const col = attribute('color', 'vec3'), aux = attribute('aux', 'vec3'); const n = worldNormal();
      let base = map ? select(aux.x.greaterThan(0.5), sRGBTransferOETF(texture(map, uv()).rgb), col) : col;
      if (name === 'mug') {
        const glaze = mix(PAL.MAG_A, PAL.CREAM, T.smoothstep(0.52, 0.78, base.g));
        base = select(aux.x.greaterThan(0.5), glaze, vec3(107/255, 74/255, 58/255));
      }
      // Reprint the original paint and wood in the brand colours, keeping atlas detail.
      const lightness = T.dot(base, vec3(0.25, 0.62, 0.13));
      const paper = mix(PAL.INK, PAL.CREAM, lightness);
      const paint = select(base.r.greaterThan(base.g), PAL.MAG_A, PAL.CYAN_A);
      const chroma = T.max(base.r, base.g).sub(T.min(T.min(base.r, base.g), base.b));
      base = mix(paper, paint.mul(lightness.mul(0.75).add(0.5)), T.smoothstep(0.1, 0.36, chroma));
      let c = mix(lit(base, n), chrome(base, n), aux.y).add(base.mul(aux.z.max(0)).mul(0.6));
      c = spill(c, n, T.positionWorld.z.mul(0.38).sub(U.time.mul(0.57)));
      if (name === 'tv') {
        const glass = sRGBTransferOETF(texture(screen, uv()).rgb).mul(1.05).add(PAL.INK.mul(0.5));
        c = select(aux.z.greaterThan(1.5), glass, c);
      }
      return vec4(finish(mix(fogged(c), PAL.CREAM, U.haze)), 1.0); })(); mats.push(m); return m; };
  function setAll(root, maps) {
    PROP_NAMES.forEach((name, i) => {
      const geo = root[name];
      if (!geo) return;
      const box = geo.boundingBox, size = box.getSize(new THREE.Vector3()), mid = box.getCenter(new THREE.Vector3()); const k = SIZE[name] / Math.max(size.x, size.y, size.z, 1e-6);
      const holder = new THREE.Group(); holder.name = 'prop_' + name; const inner = new THREE.Group(); inner.scale.setScalar(k); inner.position.copy(mid).multiplyScalar(-k); holder.add(inner);
      const mat = material(maps.get('props_atlas'), name, maps.get('screen')); const body = meshOf(geo, mat); body.name = name; inner.add(body);
      const it = { name, i, holder, body, spin: new THREE.Vector3(0.3 + 0.2 * ((i * 7) % 3), 0.5 - 0.15 * (i % 4), 0.2 + 0.1 * ((i * 5) % 3)), rot0: new THREE.Euler(i * 1.3, i * 2.1, i * 0.7), radius: 0.75 * SIZE[name] };
      body.geometry.boundingSphere.radius *= 1.6;               // (the clock's morphs reach out of its rest shape)
      group.add(holder); items.push(it); }); }
  const e = new THREE.Euler();
  const smallSlots = [0,1], wideSlots = [0,1,4], offsetX = [-0.32,0.29,0.39], offsetY = [0.2,0.29,0.04];
  // Shallow orbits in camera space keep the moving props in the margins.
  function updateHero(t, p, pointer, camera, phone) {
    const h = 2 * Math.tan(camera.fov * Math.PI / 360) * 48;
    const slots = phone ? smallSlots : wideSlots;
    for (let j=0; j<items.length; j++) { const it=items[j];
      const slot = slots.indexOf(it.i);
      it.holder.visible = slot >= 0;
      if (slot < 0) continue;
      const a = Math.PI * 2 * t / 60 + slot * 2.1;
      const x = phone ? (slot ? 0.38 : -0.38) + 0.028 * Math.cos(a)
        : offsetX[slot] + 0.058 * Math.cos(a);
      const y = phone ? 0.29 + 0.105 * Math.sin(a) : offsetY[slot] + 0.092 * Math.sin(a);
      it.holder.position.set(x * h * camera.aspect, y * h, -48).applyMatrix4(camera.matrixWorld);
      it.holder.scale.setScalar(h * (phone ? 0.052 * camera.aspect / 0.65 : 0.075));
      e.set(0.14 + 0.12 * Math.cos(a) + pointer.y * 0.07, 0.42 * Math.sin(a) - pointer.x * 0.07, 0.35 * Math.sin(2*a + 1));
      it.holder.quaternion.setFromEuler(e).premultiply(camera.quaternion);
      animate(it, t, 0);
    }
  }
  // DIVE: zOf(p) is where the lens is on the tube's axis at progress p; each prop hangs where the lens is at its own moment
  function updateTunnel(t, p, zOf) { const camZ = zOf(p);
    for (let j=0; j<items.length; j++) { const it=items[j]; const k = it.i; const z = zOf(MOMENTS[k]) - 0.4; const ang = 0.5 + k * 2.4; const rad = 1.5 + 0.3 * ((k * 3) % 2);
      const dz = camZ - z;                                      // > 0: ahead of the lens
      it.holder.visible = dz > -2.0 && dz < 24; if (!it.holder.visible) continue;
      it.holder.position.set(Math.cos(ang) * rad, Math.sin(ang) * rad * 0.8, z); it.holder.scale.setScalar(1.1);
      const turn = t * 0.22 + dz * 0.11; e.set(it.rot0.x + turn * it.spin.x, it.rot0.y + turn * it.spin.y, it.rot0.z + turn * it.spin.z); if (it.name === 'mug') e.set(0.12 + 0.14 * Math.sin(turn), 0.5 * Math.cos(turn), 0.46 * Math.sin(turn));
      it.holder.quaternion.setFromEuler(e);
      animate(it, t, 1 - THREE.MathUtils.smoothstep(Math.abs(dz), 1.5, 9)); } }
  function animate(it, t, near) {
    const d = it.body.morphTargetDictionary; if (d) { const f = it.body.morphTargetInfluences; if (d.droop !== undefined) f[d.droop] = 0.12 + 0.88 * near; if (d.wave !== undefined) f[d.wave] = 0.12 + 0.1 * Math.sin(t * 0.9); } }
  function dispose() { group.traverse((o) => { if (o.isMesh) o.geometry.dispose(); }); mats.forEach((m) => m.dispose()); }
  return { group, items, setAll, updateHero, updateTunnel, dispose };
}
