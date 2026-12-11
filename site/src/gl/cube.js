// src/gl/cube.js - THE CUBE (the look is brand/mark-p3.svg).
// The model (assets/cube.glb): a 2 m cube, +Y up; from the hero view (+X +Y +Z) its +Z face is the mark's
// left face (cyan), +X its right face (magenta), +Y carries the eye. What the engine does with it, all in TSL:
//   body      its four primitives baked into one mesh, one material: the face's colour running to the tip colour down the face (TEXCOORD_0.v), ink
//             where TEXCOORD_2.x says keyline; the underside ink, except under the drips
//   melt      the model's three morph targets (drip_hero, drip_short, sag) in the vertex stage, driven in a viscous 7 s loop (out in 45 % of it,
//             the hero drip to 0.86 of its full length, so its tip stays inside the page's box for the cube;
//             back in 55 %, the short drip a third of a cycle behind); on the install line the loop runs a little faster
//   contour   the same mesh once more, from inside out, pushed 0.11 m along its (morphed) normals, ink: the mark's outline, drips included
//   eye       flat on the top face: iris, pupil and highlight are one small square drawn by formula (round at any size: the lens goes INTO
//             the pupil); the pupil follows the pointer, clamped inside the iris, and widens on the install line; the model's two lids shut by
//             their morph target 'closed': a blink every 5-7 s at random; in the landing the eye stays shut
//   drop      dripFall(): a drop lets go of the hero drip, falls slowly at first, and spreads as a soft ring
import { THREE, T, U, PAL, finish, worldNormal } from './tsl.js';
import { bake, meshOf } from './merge.js';
const { Fn, uniform, vec2, vec3, vec4, float, uv, attribute, positionLocal, normalLocal, positionGeometry, mix, smoothstep, pow, clamp, length, max, dot, normalize, select, fwidth, cameraPosition, positionWorld } = T;

export function makeCube(gltfScene, portalTexture) {
  const group = new THREE.Group(); group.name = 'cube';
  const root = gltfScene; const bodyNode = root.getObjectByName('body'); if (!bodyNode) throw new Error('cube.glb: no node "body"');
  const isEye = (o) => /^(eye|sclera|iris|pupil|highlight|lid_upper|lid_lower)/.test(o.name);
  const kindOf = (mat) => ({ cyan: 0, magenta: 1, cream: 2, ink: 3 }[mat.name] ?? 3);
  // ------------------------------------------------------------ body and contour
  const geo = bake(bodyNode, { skip: isEye, extras: ['uv1', 'uv2'], colorOf: (mat) => [kindOf(mat), 0, 0] });      // (the colour channel carries which face it is)
  if (!geo || !geo.attributes.uv2) throw new Error('cube.glb: the body has no TEXCOORD_2');
  const u = { shade: uniform(1), lampK: uniform(0), lampDir: uniform(new THREE.Vector3(0, 1, 0)) };
  const bodyMat = new THREE.MeshBasicNodeMaterial(); bodyMat.fog = false;
  bodyMat.fragmentNode = Fn(() => { const kind = attribute('color', 'vec3').x, down = uv().y, drip = attribute('uv1', 'vec2'), key = attribute('uv2', 'vec2').x;
    const k = pow(clamp(float(1).sub(down), 0.0, 1.0), 0.6);
    const under = mix(mix(PAL.INK, PAL.CYAN_B, smoothstep(0.02, 0.10, drip.x)), PAL.MAG_B, smoothstep(0.02, 0.10, drip.y));
    const c = select(kind.lessThan(0.5), mix(PAL.CYAN_B, PAL.CYAN_A, k), select(kind.lessThan(1.5), mix(PAL.MAG_B, PAL.MAG_A, k), select(kind.lessThan(2.5), PAL.CREAM, under))).toVar();
    // in space the lamp warms the side turned to it; the mark's own gradients carry the faces otherwise
    const ld = max(dot(worldNormal(), u.lampDir), 0.0);
    c.mulAssign(mix(vec3(1.0), vec3(1.06, 0.98, 0.90), u.lampK.mul(ld)).mul(float(1).add(u.lampK.mul(ld.mul(0.55).sub(0.30)))).mul(u.shade));
    const aa = fwidth(key).mul(1.2).add(1e-4);
    return vec4(finish(mix(c, PAL.INK, smoothstep(0.02, aa.add(0.02), key))), 1.0); })();
  const body = meshOf(geo, bodyMat); body.name = 'cube_body'; body.frustumCulled = false; group.add(body);
  const hullMat = new THREE.MeshBasicNodeMaterial(); hullMat.side = THREE.BackSide; hullMat.fog = false;
  hullMat.positionNode = positionLocal.add(normalize(normalLocal).mul(0.11)); hullMat.fragmentNode = vec4(finish(PAL.INK), 1.0);
  const hull = meshOf(geo, hullMat); hull.name = 'cube_contour'; hull.frustumCulled = false; hull.morphTargetInfluences = body.morphTargetInfluences; group.add(hull);
  const MT = body.morphTargetDictionary || {};

  // ------------------------------------------------------------ the eye
  const eye = new THREE.Group(); eye.position.set(0, 1, 0); group.add(eye);
  const ue = { asleep: uniform(0), opening: uniform(0), pupil: uniform(new THREE.Vector3(0, 0, 1)) };     // the pupil's place on the face (x, z) and its scale
  const irisGeo = new THREE.BufferGeometry(); const H = 0.469;
  irisGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-H, 0.004, -H, H, 0.004, -H, H, 0.004, H, -H, 0.004, H]), 3)); irisGeo.setIndex([0, 2, 1, 0, 3, 2]);
  const irisMat = new THREE.MeshBasicNodeMaterial(); irisMat.fog = false; irisMat.side = THREE.DoubleSide; irisMat.polygonOffset = true; irisMat.polygonOffsetFactor = -2; irisMat.polygonOffsetUnits = -8;
  irisMat.fragmentNode = Fn(() => { const e = positionGeometry.xz; const aa = fwidth(e.x).add(fwidth(e.y)).add(1e-5);
    const disc = (centre, r) => float(1).sub(smoothstep(aa.negate(), aa, length(e.sub(centre)).sub(r)));
    const c = vec3(PAL.CREAM).toVar();                           // the white of the eye, in the square's two free corners
    c.assign(mix(c, PAL.IRIS, disc(vec2(0, 0), 0.469)));
    c.assign(mix(c, PAL.INK, disc(ue.pupil.xy, ue.pupil.z.mul(0.253))));
    c.assign(mix(c, PAL.CREAM, disc(ue.pupil.xy.mul(0.6).add(vec2(0.0, -0.215)), 0.094).mul(smoothstep(0.50, 0.46, length(e)))));
    // At a distance the two closed lids collapse into an ink square. Resolve the
    // sleeping eye as a single curved seam in the top face's diagonal coordinates.
    const x = e.x.sub(e.y).mul(0.7071), y = e.x.add(e.y).mul(0.7071);
    const seam = y.sub(0.1).add(x.mul(x).mul(0.86));
    const edge = length(vec2(max(T.abs(x).sub(0.39), 0), seam)).sub(0.058);
    c.assign(mix(c, mix(PAL.INK, PAL.CREAM, smoothstep(aa.mul(-0.45), aa.mul(0.45), edge)), ue.asleep));
    // A live view down the tube opens *inside* the pupil. By the scene hand-off it covers every pixel.
    const aperture = disc(ue.pupil.xy, ue.pupil.z.mul(0.253).mul(ue.opening));
    const tube = T.texture(portalTexture, T.screenUV).rgb;
    return vec4(finish(mix(c.mul(u.shade), tube, aperture.mul(T.smoothstep(0, 0.08, ue.opening)))), 1.0); })();
  const iris = new THREE.Mesh(irisGeo, irisMat); iris.name = 'eye_iris'; iris.renderOrder = 2; iris.frustumCulled = false; eye.add(iris);
  // the two lids, from the model (their place under the model's `eye` node kept)
  const lids = []; const eyeNode = root.getObjectByName('eye');
  for (const n of ['lid_upper', 'lid_lower']) { const src = root.getObjectByName(n); if (!src) continue; const g = bake(src, {}); if (!g) continue;
    const m = new THREE.MeshBasicNodeMaterial(); m.fog = false; m.side = THREE.DoubleSide; m.polygonOffset = true; m.polygonOffsetFactor = -4; m.polygonOffsetUnits = -16; m.fragmentNode = vec4(finish(PAL.INK), 1.0);
    const lid = meshOf(g, m); lid.name = n; lid.renderOrder = 3; lid.frustumCulled = false; src.updateWorldMatrix(true, false);
    lid.applyMatrix4(new THREE.Matrix4().copy(root.matrixWorld).invert().multiply(src.matrixWorld)); group.add(lid); lids.push(lid); }
  void eyeNode;

  // ------------------------------------------------------------ the drop that lets go, and its ring
  const dropMat = new THREE.MeshBasicNodeMaterial(); dropMat.fog = false;
  dropMat.fragmentNode = Fn(() => { const n = worldNormal(), v = normalize(cameraPosition.sub(positionWorld)); const nv = dot(n, v); const aa = fwidth(nv).mul(0.75).add(1e-4);
    const c = mix(PAL.CYAN_B, PAL.CYAN_A, smoothstep(0.9, 0.3, nv));
    return vec4(finish(mix(c, PAL.INK, float(1).sub(smoothstep(float(0.55).sub(aa), float(0.55).add(aa), nv)))), 1.0); })();
  const drop = new THREE.Mesh(new THREE.SphereGeometry(0.2, 20, 14), dropMat); drop.visible = false; drop.position.set(0.30, -2, 0.92); group.add(drop);
  const ur = { t: uniform(0) };
  const ringMat = new THREE.MeshBasicNodeMaterial(); ringMat.transparent = true; ringMat.depthWrite = false; ringMat.fog = false;
  ringMat.fragmentNode = Fn(() => { const r = length(positionGeometry.xz); const R = float(1).sub(T.exp(ur.t.mul(-1.6))).mul(1.25).add(0.16); const w = float(1).sub(smoothstep(0.0, 2.2, ur.t).mul(0.6)).mul(0.10);
    const ring = smoothstep(w, 0.0, T.abs(r.sub(R))), pool = float(1).sub(smoothstep(R.mul(0.55), R.mul(0.8), r)).mul(0.35);
    const a = max(ring, pool).mul(float(1).sub(smoothstep(0.9, 2.6, ur.t))).mul(smoothstep(0.0, 0.12, ur.t)).mul(0.85);
    return vec4(finish(mix(PAL.CYAN_B, PAL.CYAN_A, ring)), a); })();
  const ring = new THREE.Mesh(new THREE.PlaneGeometry(4, 4).rotateX(-Math.PI / 2), ringMat); ring.visible = false; ring.position.set(0.30, -3.3, 0.92); group.add(ring);

  // ------------------------------------------------------------ what moves
  const st = { drip: 0, hover: 0, blinkAt: 2.5 + Math.random() * 2, blink: -1, px: 0, pz: 0, fall: -1, splash: -1, recoil: 0, tipY: -2, fallFrom: 0 };
  const LOOP = 7.0, BPM = 115;
  const wave = (x) => { x = ((x % 1) + 1) % 1; const k = x < 0.45 ? x / 0.45 : 1 - (x - 0.45) / 0.55; return k * k * (3 - 2 * k); };
  // o: { pointer (Vector2, x right, y up), hover, closed 0..1, dilate, lampDir (world, Vector3) | null, lamp 0..1, shade, still 0..1 }
  function update(dt, t, o) {
    ue.opening.value = o.opening;
    st.hover += ((o.hover ? 1 : 0) - st.hover) * Math.min(1, dt * 5);
    st.drip += dt * (1 + 0.6 * st.hover) * (1 - 0.7 * o.still);
    // the eye: a blink every 5-7 s at random (0.09 s shut, 0.2 s open again)
    if (st.blink < 0 && t > st.blinkAt) st.blink = 0;
    let open = 1; if (st.blink >= 0) { st.blink += dt; const b = st.blink; open = b < 0.09 ? 1 - b / 0.09 : b < 0.13 ? 0 : Math.min(1, (b - 0.13) / 0.2); if (b > 0.33) { st.blink = -1; st.blinkAt = t + 5 + Math.random() * 2; } }
    open = Math.min(Math.max(o.still, open * open * (3 - 2 * open)), 1 - o.closed);
    for (const l of lids) if (l.morphTargetDictionary && l.morphTargetDictionary.closed !== undefined) l.morphTargetInfluences[l.morphTargetDictionary.closed] = 1 - open;
    ue.asleep.value = o.closed;
    for (const l of lids) l.visible = !o.closed;
    iris.visible = open > 0.02 || !!o.closed;
    // the pupil: towards the pointer, in the face's plane (as the hero lens sees the face: right = (+x, -z), up = (-x, -z)), never out of the iris
    const pz = 1 + 0.42 * st.hover * (1 - o.still) + o.dilate; const maxOff = Math.max(0, 0.469 - 0.253 * pz - 0.03);
    const tx = (o.pointer.x - o.pointer.y) * 0.7071 * 0.26, tz = (-o.pointer.x - o.pointer.y) * 0.7071 * 0.26; const a = Math.min(1, dt * 6);
    st.px += (tx - st.px) * a; st.pz += (tz - st.pz) * a; const l = Math.hypot(st.px, st.pz), k = l > maxOff ? maxOff / l : 1; ue.pupil.value.set(st.px * k * (1 - o.still), st.pz * k * (1 - o.still), pz);
    // the melt
    const ph = o.reduced ? 0.45 : st.drip / LOOP; st.recoil *= Math.exp(-dt * 0.9);
    const hero = (0.40 + 0.46 * wave(ph)) * (1 - 0.35 * st.recoil), short = 0.45 + 0.55 * wave(ph + 0.37), sag = 0.8 + 0.2 * wave(ph + 0.6); const f = body.morphTargetInfluences;
    if (f) { if (MT.drip_hero !== undefined) f[MT.drip_hero] = hero; if (MT.drip_short !== undefined) f[MT.drip_short] = short; if (MT.sag !== undefined) f[MT.sag] = sag; }
    st.tipY = -1 - 1.05 * hero;
    u.shade.value = o.shade; u.lampK.value = o.lamp; if (o.lampDir) u.lampDir.value.copy(o.lampDir);
    // the drop that fell
    if (st.fall >= 0) { st.fall += dt; const tf = st.fall; const y = st.fallFrom - 0.25 * tf - 2.1 * tf * tf; const ground = ring.position.y;
      if (y > ground + 0.15) { drop.visible = true; const s = 0.6 + 0.4 * Math.min(1, tf / 0.35), stretch = 1 + 0.5 * Math.min(1, tf * 0.8); drop.position.y = y + 0.2 * s * stretch; drop.scale.set(s / Math.sqrt(stretch), s * stretch, s / Math.sqrt(stretch)); }
      else { drop.visible = false; if (st.splash < 0) st.splash = 0; }
      if (st.splash >= 0) { st.splash += dt; ring.visible = true; ur.t.value = st.splash; if (st.splash > 2.7) { ring.visible = false; st.fall = -1; st.splash = -1; } } }
    // breathing on the downbeat of 115 bpm (a bar of four beats), 1.5 %; never faster
    const bar = (t * BPM / 60 / 4) % 1; return 1 + 0.015 * Math.exp(-bar * 5.0) * (1 - Math.exp(-bar * 60)) * (1 - o.still);
  }
  function dripFall() { if (st.fall >= 0) return; st.fallFrom = st.tipY + 0.1; st.fall = 0; st.splash = -1; st.recoil = 1; }
  function dispose() { group.traverse((o) => { if (o.isMesh) { o.geometry.dispose(); o.material.dispose(); } }); }
  return { group, update, dripFall, dispose, triangles: geo.index.count / 3 * 2 };
}