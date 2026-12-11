// src/gl/tunnel.js - the tube's five portals: ONE instanced mesh (one draw call). A ring each across the tube (the lens goes through its opening),
// op-art spokes that turn, alternately cyan and magenta with cream and ink (cyan and magenta never on one surface), an ink lip.
import { THREE, T, U, PAL, finish, fogged } from './tsl.js';
import { TUNNEL } from './background.js';
const { Fn, uniform, vec4, float, positionGeometry, positionWorld, length, atan, fract, floor, mod, select, smoothstep, clamp, mix, step, sin, fwidth } = T;

export function makePortals() {
  const u = { lift: uniform(1) };
  const geo = new THREE.RingGeometry(2.05, TUNNEL.R + 0.05, 72, 1);
  const mat = new THREE.MeshBasicNodeMaterial(); mat.side = THREE.DoubleSide; mat.fog = false;
  mat.fragmentNode = Fn(() => { const p = positionGeometry.xy; const r = length(p), a = atan(p.y, p.x);
    const hue = mod(floor(positionWorld.z.negate().sub(7.0).div(11.0).add(0.5)), 2.0);          // which portal: even cyan, odd magenta
    const A = select(hue.lessThan(0.5), PAL.CYAN_A, PAL.MAG_A), B = select(hue.lessThan(0.5), PAL.CYAN_B, PAL.MAG_B), dir = select(hue.lessThan(0.5), 1.0, -1.0);
    const n = 18.0; const inner = step(r, 2.62);
    const sp = fract(a.add(dir.mul(U.time).mul(0.17)).div(6.2831853).mul(n).add(float(1).sub(inner).mul(0.5)));
    const fw = fwidth(r).div(r).div(6.2831853).mul(n).mul(1.5).add(1e-4).min(0.5);
    const s = clamp(smoothstep(float(0.5).sub(fw), float(0.5).add(fw), sp).mul(float(1).sub(smoothstep(float(1).sub(fw), 1.0, sp))).add(float(1).sub(smoothstep(0.0, fw, sp))), 0.0, 1.0);
    const fr = fwidth(r).add(1e-4);
    const reverse = select(hue.lessThan(0.5), PAL.MAG_A, PAL.CYAN_A);
    const c0 = mix(mix(A, reverse, inner), select(inner.greaterThan(0.5), PAL.CREAM, PAL.INK), s);
    const c1 = mix(c0, PAL.INK, float(1).sub(smoothstep(float(2.17).sub(fr), float(2.17).add(fr), r)));                          // the lip
    const c2 = mix(c1, PAL.INK, smoothstep(float(2.58).sub(fr), 2.60, r).mul(float(1).sub(smoothstep(2.64, float(2.66).add(fr), r))));      // the seam between the two bands
    const pulse = sin(positionWorld.z.mul(0.35).add(U.time.mul(0.9))).mul(0.14).add(0.86);
    // Only the cream segments emit; preserve the ink lip and seam.
    const cream = smoothstep(0.75, 0.90, c2.g).mul(inner).mul(s)
      .mul(float(1).sub(smoothstep(7, 19, length(positionWorld.sub(T.cameraPosition)))));
    const lit = mix(fogged(c2.mul(pulse)), PAL.CREAM, cream);
    return vec4(finish(mix(PAL.INK, lit, u.lift)), 1.0); })();
  const mesh = new THREE.InstancedMesh(geo, mat, TUNNEL.rings.length); mesh.name = 'portals'; mesh.frustumCulled = false;
  const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), P = new THREE.Vector3(), S = new THREE.Vector3(1, 1, 1), Z = new THREE.Vector3(0, 0, 1);
  TUNNEL.rings.forEach((z, i) => { Q.setFromAxisAngle(Z, i * 0.6); P.set(0, 0, z); M.compose(P, Q, S); mesh.setMatrixAt(i, M); }); mesh.instanceMatrix.needsUpdate = true;
  return { mesh, uniforms: u, dispose() { geo.dispose(); mat.dispose(); } };
}