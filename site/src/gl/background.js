// Each backdrop uses one far-plane triangle. The breathing print, tube
// and stars share a pigment cycle and a common optical centre.
import { THREE, T, U, PAL, centred, finish } from './tsl.js';
import { flowerPaper, afterimage, diveInk } from './process.js';
const { Fn, uniform, vec2, vec3, vec4, float, texture, positionGeometry, sin, cos, exp, dot, mix, smoothstep, length, abs, fract, floor, sqrt, max, min, atan, asin, clamp, select, fwidth, normalize, mod, step, cameraPosition, screenCoordinate, screenSize } = T;

export const TUNNEL = { R: 3.2, L: 56, rings: [-7, -18, -29, -40, -51] };

export function fullScreen(fragment) { const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
  const mat = new THREE.MeshBasicNodeMaterial(); mat.vertexNode = vec4(positionGeometry.xy, 0.99995, 1.0); mat.fragmentNode = fragment; mat.depthWrite = false; mat.depthTest = true; mat.fog = false;
  const mesh = new THREE.Mesh(geo, mat); mesh.frustumCulled = false; mesh.renderOrder = 900; return mesh; }

export function makeBackground(noiseTex, farTexture, softTexture, blurredTexture) {
  const u = {
    plate: uniform(new THREE.Vector3()), center: uniform(new THREE.Vector2(0.1, 0.37)), margin: uniform(1), dive: uniform(0), sky: uniform(0),
    shadow: uniform(new THREE.Vector3(0, -0.2, 0.2)), shadowK: uniform(1), textY: uniform(-0.28), farMix: uniform(0), farStep: uniform(new THREE.Vector2()), R: uniform(TUNNEL.R), L: uniform(TUNNEL.L) };
  // ---------------------------------------------------------------- HERO: paper
  const blurMesh = fullScreen(Fn(() => {
    // Five Gaussian weights per axis folded into three linear samples. Offsets are
    // in source texels, so the blur stays smooth when the paper's resolution changes.
    const far = vec4(0).toVar();
    for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) {
      const offset = u.farStep.mul(vec2(x * 1.28, y * 1.28));
      const weight = (x ? 0.30 : 0.40) * (y ? 0.30 : 0.40);
      far.addAssign(texture(farTexture, T.screenUV.add(offset)).mul(weight));
    }
    return far;
  })());
  const paper = Fn(() => {
    const p = centred(), t = U.time;
    // the field bends round the pointer, as a slow stream round a stone
    const d = p.sub(U.pointer.mul(vec2(U.aspect.mul(0.5), 0.5))), r2 = dot(d, d);
    const q = p.add(d.mul(exp(r2.div(-0.05)).mul(0.16))).add(vec2(d.y.negate(), d.x).mul(exp(r2.div(-0.09)).mul(0.22))).mul(0.34);
    const w1 = texture(noiseTex, q.add(vec2(t.mul(0.0052), t.mul(-0.0043)))).xy;
    const w2 = texture(noiseTex, q.add(w1.mul(0.8)).add(vec2(0.37, 0.11)).add(vec2(t.mul(-0.0031), t.mul(0.0027)))).yz;
    const f = texture(noiseTex, q.add(w2.mul(0.75)).add(vec2(0.71, 0.53))).x;
    const m = sin(f.mul(15.0).add(w2.x.mul(2.5)));
    const vc = smoothstep(0.55, 0.98, m), vm = smoothstep(0.55, 0.98, m.negate());        // cyan veins and magenta veins: separate bands
    // calmer where the text stands: the middle column, from under the cube to the bottom
    const plate = vec2(p.x.div(U.aspect.mul(0.44)), p.y.sub(u.textY).div(0.28));
    const calm = float(1).sub(smoothstep(0.52, 1.2, length(plate)));
    const k = mix(0.08, 0.025, calm);
    const c = vec3(PAL.CREAM).toVar();
    c.assign(mix(c, PAL.CYAN_A, vc.mul(k))); c.assign(mix(c, PAL.MAG_A, vm.mul(k)));
    c.mulAssign(float(1).sub(smoothstep(0.35, 1.1, length(p.mul(vec2(0.8, 1.0)))).mul(0.035)));          // the paper darkens a little towards its edges
    c.addAssign(texture(noiseTex, screenCoordinate.xy.div(256.0)).w.sub(0.5).mul(0.014));               // grain
    c.assign(flowerPaper(p, w2, u, c));
    const s = p.sub(u.shadow.xy).div(vec2(u.shadow.z.mul(1.9), u.shadow.z.mul(0.5)));                   // the cube's soft shadow on the paper
    c.assign(mix(c, PAL.INK, exp(dot(s, s).mul(-1.6)).mul(u.shadowK).mul(0.10)));
    const far = texture(blurredTexture, T.screenUV);
    const printed = c.mul(float(1).sub(far.a.mul(u.farMix))).add(far.rgb.mul(u.farMix));
    // Knock the finished composite back to paper, including shadow, props and grain.
    // Soft superellipse hugs the pill corners; ink coverage is 6% throughout its core.
    const xy = abs(vec2(p.x, p.y.sub(u.plate.z)).div(u.plate.xy));
    const square = xy.mul(xy);
    const knockout = float(1).sub(smoothstep(1, 3.5, dot(square, square)))
      .mul(float(1).sub(smoothstep(0.13, 0.65, u.dive)));
    return vec4(finish(mix(printed, PAL.CREAM, knockout.mul(0.94))), 1.0);
  });
  // ---------------------------------------------------------------- TUNNEL and SPACE
  const hash2 = (p) => { const n = fract(sin(dot(p, vec2(127.1, 311.7))).mul(43758.5453)); return vec2(n, fract(sin(dot(p, vec2(269.5, 183.3))).mul(43758.5453))); };
  const space = (d, sky = true) => {
    const a = vec2(atan(d.x, d.z.negate()), asin(clamp(d.y, -1.0, 1.0)));
    const n1 = texture(noiseTex, a.mul(0.21).add(vec2(0.31, 0.04)).add(U.time.mul(0.0006))).x, n2 = texture(noiseTex, a.mul(0.33).add(vec2(-0.13, 0.57))).z;
    const c = vec3(PAL.SPACE).toVar();
    c.assign(mix(c, PAL.MAG_A.mul(0.55), smoothstep(0.50, 0.80, n1).mul(0.20)));
    c.assign(mix(c, PAL.CYAN_A.mul(0.28), smoothstep(0.48, 0.82, n2).mul(0.24)));
    for (const [sc, size, thr, gain] of [[46.0, 0.045, 0.80, 0.75], [21.0, 0.085, 0.90, 1.0]]) { const g = a.mul(sc), id = floor(g), h = hash2(id.add(sc));
      const o = fract(g).sub(0.5).sub(h.sub(0.5).mul(0.7)); const sz = h.x.add(0.5).mul(size);
      const tw = sin(U.time.mul(h.x.add(0.7)).add(h.y.mul(40.0))).mul(0.25).add(0.75);
      c.addAssign(PAL.CREAM.mul(step(thr, h.y)).mul(tw).mul(smoothstep(sz, 0.0, length(o))).mul(gain)); }
    return sky ? afterimage(c, centred(), u.sky) : c;
  };
  const tube = Fn(() => {
    const ndc = screenCoordinate.xy.div(screenSize).mul(2.0).sub(1.0);
    const d = normalize(U.camR.mul(ndc.x.mul(U.tan.x)).add(U.camU.mul(ndc.y.negate().mul(U.tan.y))).add(U.camF)); const o = cameraPosition;
    const sp = space(d, false);
    const a = max(dot(d.xy, d.xy), 1e-6), b = dot(o.xy, d.xy), cc = dot(o.xy, o.xy).sub(u.R.mul(u.R));
    const t = b.negate().add(sqrt(max(b.mul(b).sub(a.mul(cc)), 0.0))).div(a); const h = o.add(d.mul(t));
    const inside = step(cc, 0.0).mul(step(u.L.negate(), o.z)).mul(step(u.L.negate(), h.z));      // the lens is in the tube and the ray meets its wall before its end
    // Fluted tube with a slowly travelling pressure wave. Coordinates remain
    // continuous across the polar seam, and the scroll never reverses the camera.
    const theta = atan(h.y, h.x);
    // The painted wall flows with the lens, leaving the true parallax to the
    // five physical corollas. A fast fling cannot sweep dozens of alternating
    // high-contrast stripes past the viewer.
    const inkZ = h.z.sub(o.z.mul(0.977)).sub(U.time.mul(0.38));
    const pulseZ = U.time.mul(0.82).add(inkZ.mul(0.33));
    const flower = cos(theta.mul(6).add(sin(pulseZ).mul(1.1)));
    const helix = sin(theta.mul(3).sub(pulseZ.mul(0.52)));
    const z = inkZ.add(flower.mul(0.53)).add(helix.mul(0.42)).add(sin(pulseZ).mul(0.51));
    const ang = theta.add(sin(z.mul(0.76).add(U.time.mul(0.41))).mul(0.21))
      .add(flower.mul(0.08)).add(helix.mul(0.10));
    const bw = 1.48, zs = z.div(bw), zi = floor(zs), zf = fract(zs);
    const par = fract(zi.mul(0.5)).mul(2.0);                                   // 0: a light ring, 1: an ink ring
    const turn = select(par.lessThan(0.5), 1.0, -1.0).mul(U.time).mul(0.098).add(zi.mul(0.37));
    const wn = 12.0; const w = fract(ang.add(turn).div(6.2831853).mul(wn));
    // Floor-based parity also works for negative Z on WGSL (remainder differs from GLSL mod).
    // Stagger the dye around each petal as well as along the flight. The
    // bordering band carries the opposite ink, so the wall never goes neutral.
    const phase = ang.mul(3).add(zi.mul(1.72)).add(zf.mul(0.86)).add(U.time.mul(0.48));
    const light = diveInk(phase);
    const reverse = diveInk(phase.add(3.14159));
    const shadow = mix(PAL.INK, reverse, 0.31);
    // (the widths of one pixel in ring and wedge units, from the geometry instead of screen derivatives: no seam where the angle wraps)
    const px = t.mul(U.tan.y).mul(2.0).div(screenSize.y);
    const fz = px.div(bw).div(sqrt(a)).mul(1.5).add(1e-4).min(0.5), fw = px.div(u.R).div(6.2831853).mul(wn).mul(1.5).add(1e-4).min(0.5);
    const edge = smoothstep(0.0, fz, zf).mul(float(1).sub(smoothstep(float(1).sub(fz), 1.0, zf)));
    const wedge = clamp(smoothstep(float(0.5).sub(fw), float(0.5).add(fw), w).mul(float(1).sub(smoothstep(float(1).sub(fw), 1.0, w))).add(float(1).sub(smoothstep(0.0, fw, w))), 0.0, 1.0);
    const painted = mix(light, shadow, wedge);
    const paper = mix(reverse.mul(0.76), mix(light, PAL.CREAM, 0.84), wedge);
    const ring0 = select(par.lessThan(0.5), painted, paper);
    const lip = smoothstep(0.87, 0.94, zf).mul(edge);
    const ring1 = mix(mix(PAL.INK, ring0, edge), reverse, lip);
    const fine = smoothstep(0.35, 0.9, max(fz, fw));           // too fine to draw (far away): the mean, so it never shimmers
    const mean = mix(light, shadow, 0.45);
    const ring = mix(ring1, mean, fine);
    const pulse = sin(z.mul(0.35).add(U.time.mul(0.9))).mul(0.08).add(1.03);      // a slow pulse of light running down the tube
    const fog = float(1).sub(exp(max(t.sub(1.5), 0.0).mul(-0.032)));
    // Preserve the paper white on nearby spokes; distant ones still recede into fog.
    const cream = par.mul(wedge).mul(edge).mul(float(1).sub(smoothstep(0.27, 0.52, zf)))
      .mul(float(1).sub(smoothstep(7, 19, t)));
    const mist = mix(U.far, light, 0.18);
    const wall = mix(mix(ring.mul(pulse), mist, fog), PAL.CREAM, cream);
    return vec4(finish(mix(sp, wall, inside)), 1.0);
  });
  // SPACE alone, once the lens is out of the tube (the landing, where a visitor stays longest): no tube arithmetic at all
  const spaceOnly = Fn(() => { const ndc = screenCoordinate.xy.div(screenSize).mul(2.0).sub(1.0);
    return vec4(finish(space(normalize(U.camR.mul(ndc.x.mul(U.tan.x)).add(U.camU.mul(ndc.y.negate().mul(U.tan.y))).add(U.camF)))), 1.0); });
  const paperMesh = fullScreen(paper()), tubeMesh = fullScreen(tube()), spaceMesh = fullScreen(spaceOnly()); paperMesh.name = 'bg_paper'; tubeMesh.name = 'bg_tube'; spaceMesh.name = 'bg_space'; tubeMesh.visible = false; spaceMesh.visible = false;
  const softMesh = fullScreen(texture(softTexture, T.screenUV));
  softMesh.visible = false;
  return { paperMesh, softMesh, blurMesh, tubeMesh, spaceMesh, uniforms: u };
}
