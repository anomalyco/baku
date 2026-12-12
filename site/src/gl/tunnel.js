// src/gl/tunnel.js - the tube's five portals: ONE instanced mesh (one draw call). A ring each across the tube (the lens goes through its opening),
// Different phases around each portal, with cream glints and a dark lip.
import { THREE, T, U, PAL, finish, fogged } from './tsl.js';
import { TUNNEL } from './background.js';
import { diveInk } from './process.js';
const { Fn, vec4, float, positionGeometry, positionWorld, length, atan, fract, floor, mod, select, smoothstep, clamp, mix, step, sin, fwidth } = T;

export function makePortals() {
  const geo = new THREE.RingGeometry(2.05, TUNNEL.R + 0.05, 144, 5);
  const mat = new THREE.MeshBasicNodeMaterial(); mat.side = THREE.DoubleSide; mat.fog = false;
  // The openings flex into alternating six- and twelve-petal corollas.
  // Keep the outside edge welded to the wall.
  mat.positionNode = Fn(() => {
    const p = T.positionLocal;
    const r = length(p.xy);
    const a = atan(p.y, p.x);
    const phase = U.time.mul(0.81);
    const petal = T.cos(a.mul(6).add(phase)).mul(0.15)
      .add(T.sin(a.mul(12).sub(phase)).mul(0.046)).add(sin(phase).mul(0.085));
    const bend = float(1).sub(smoothstep(2.05, 3.22, r)).mul(petal);
    return T.vec3(p.xy.mul(bend.add(1)), p.z.add(bend.mul(1.3)));
  })();
  mat.fragmentNode = Fn(() => { const p = positionGeometry.xy; const r = length(p), a = atan(p.y, p.x);
    const hue = mod(floor(positionWorld.z.negate().sub(7.0).div(11.0).add(0.5)), 2.0);          // which portal: even cyan, odd magenta
    const dir = select(hue.lessThan(0.5), 1.0, -1.0);
    const n = 12.0; const inner = step(r, 2.62);
    const sp = fract(a.add(dir.mul(U.time).mul(0.11)).add(sin(r.mul(6).add(U.time.mul(0.66))).mul(0.11)).div(6.2831853).mul(n).add(float(1).sub(inner).mul(0.5)));
    const fw = fwidth(r).div(r).div(6.2831853).mul(n).mul(1.5).add(1e-4).min(0.5);
    const s = clamp(smoothstep(float(0.5).sub(fw), float(0.5).add(fw), sp).mul(float(1).sub(smoothstep(float(1).sub(fw), 1.0, sp))).add(float(1).sub(smoothstep(0.0, fw, sp))), 0.0, 1.0);
    const fr = fwidth(r).add(1e-4);
    const phase = a.mul(3).add(r.mul(2.1)).add(positionWorld.z.mul(0.25)).sub(U.time.mul(0.54));
    const print = diveInk(phase);
    const counter = diveInk(phase.add(3.14159));
    const enamel = mix(counter, PAL.CREAM, smoothstep(2.27, 2.55, r));
    const c0 = mix(print, select(inner.greaterThan(0.5), enamel, counter.mul(0.34)), s);
    const c1 = mix(c0, PAL.INK, float(1).sub(smoothstep(float(2.17).sub(fr), float(2.17).add(fr), r)));                          // the lip
    const c2 = mix(c1, PAL.INK, smoothstep(float(2.58).sub(fr), 2.60, r).mul(float(1).sub(smoothstep(2.64, float(2.66).add(fr), r))));      // the seam between the two bands
    const pulse = sin(positionWorld.z.mul(0.35).add(U.time.mul(0.9))).mul(0.09).add(1.04);
    // Only the cream segments emit; preserve the ink lip and seam.
    const cream = smoothstep(2.40, 2.52, r).mul(float(1).sub(smoothstep(2.54, 2.59, r))).mul(s)
      .mul(float(1).sub(smoothstep(7, 19, length(positionWorld.sub(T.cameraPosition)))));
    const lit = mix(mix(fogged(c2.mul(pulse)), c2, 0.33), PAL.CREAM, cream);
    // Keep the moving portals saturated, while compressing the white/ink
    // contrast when the camera is crossing multiple rings per second.
    const rolling = mix(lit, print.mul(0.70), U.motion.mul(0.38));
    return vec4(finish(rolling), 1.0); })();
  const mesh = new THREE.InstancedMesh(geo, mat, TUNNEL.rings.length); mesh.name = 'portals'; mesh.frustumCulled = false;
  const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), P = new THREE.Vector3(), S = new THREE.Vector3(1, 1, 1), Z = new THREE.Vector3(0, 0, 1);
  TUNNEL.rings.forEach((z, i) => { Q.setFromAxisAngle(Z, i * 0.6); P.set(0, 0, z); M.compose(P, Q, S); mesh.setMatrixAt(i, M); }); mesh.instanceMatrix.needsUpdate = true;
  return { mesh, dispose() { geo.dispose(); mat.dispose(); } };
}