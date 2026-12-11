// src/gl/lamp.js - the mushroom lamp (assets/lamp.glb): once, afloat in the landing's space, the one warm light.
// Baked into one mesh; its cap glows (the model's magenta cap with cream spots), and U.lampPos / U.lamp light everything else from where it is.
import { THREE, T, U, finish, lit, worldNormal } from './tsl.js';
import { bake } from './merge.js';
const { Fn, uniform, vec3, vec4, float, uv, attribute, texture, select, sRGBTransferOETF, mix } = T;

export function makeLamp() {
  const group = new THREE.Group(); group.name = 'lamp'; group.visible = false; const holder = new THREE.Group(); group.add(holder); const u = { k: uniform(0) }; let mesh = null, halo = null;
  function set(root) { const geo = bake(root, {}); if (!geo) return; const map = geo.userData.map; const size = geo.boundingBox.getSize(new THREE.Vector3());
    const mat = new THREE.MeshBasicNodeMaterial(); mat.fog = false;
    mat.fragmentNode = Fn(() => { const col = attribute('color', 'vec3'), aux = attribute('aux', 'vec3');
      const base = map ? select(aux.x.greaterThan(0.5), sRGBTransferOETF(texture(map, uv()).rgb), col) : col;
      const glow = aux.z.min(1.0).mul(u.k); const dark = base.mul(0.22);
      return vec4(finish(mix(dark, base.mul(vec3(1.06, 1.0, 0.96)), glow.max(u.k.mul(0.35)))), 1.0); })();
    mesh = new THREE.Mesh(geo, mat); mesh.scale.setScalar(1.4 / Math.max(size.x, size.y, size.z, 1e-6)); holder.add(mesh);
    // its light in the dark: a soft warm halo that always faces the lens (one small blended square, the landing's only one)
    const hm = new THREE.SpriteNodeMaterial(); hm.transparent = true; hm.depthWrite = false; hm.fog = false; hm.blending = THREE.AdditiveBlending;
    hm.fragmentNode = Fn(() => { const d = uv().sub(0.5).length().mul(2.0); const a = T.exp(d.mul(d).mul(-5.0)).mul(T.smoothstep(1.0, 0.7, d)).mul(u.k).mul(0.42); return vec4(vec3(1.0, 0.66, 0.42).mul(a).mul(float(1).sub(U.ink)), a); })();
    halo = new THREE.Sprite(hm); halo.scale.setScalar(7.5); halo.position.y = 0.15; group.add(halo); }
  function update(t, k, at) { group.visible = k > 0.001 && !!mesh; if (!group.visible) { U.lamp.value = 0; return; }
    group.position.copy(at); group.position.y += 0.18 * Math.sin(t * 0.5); holder.rotation.set(0.12 * Math.sin(t * 0.31), t * 0.12, 0.1 * Math.cos(t * 0.27));
    u.k.value = k * (0.9 + 0.1 * Math.sin(t * 1.25)); U.lampPos.value.copy(group.position); U.lamp.value = k * 1.6; }
  void lit; void worldNormal;
  return { group, set, update, dispose() { if (mesh) { mesh.geometry.dispose(); mesh.material.dispose(); } if (halo) halo.material.dispose(); } };
}
