// One TSL scene for WebGPU and WebGL2. The page owns the hero box and smoothed timeline.
// At rest only the distant props need a small render target. During the eye transition the
// iris samples the live tunnel; once inside, the tunnel renders directly to the canvas.
import { THREE, U, makeNoiseTexture } from './tsl.js';
import { makeBackground, TUNNEL } from './background.js';
import { makeCube } from './cube.js';
import { makePortals } from './tunnel.js';
import { makeProps } from './props.js';
import { makeShrooms } from './shrooms.js';
import { makeLamp } from './lamp.js';
import { makeLoader } from './assets.js';

// Where things happen on the 0..1 scroll (the page's scroll positions over 300: the page is 400vh tall, so p = scrollY / 300vh).
export const TIMELINE = { rise: 0.10, hero: 0.333, irisFull: 0.32, cardIn: 0.383, swap: 0.36, cardOut: 0.667, landing: 0.733, settled: 0.78 };
const TIERS = { high: { maxPixels: 3.2e6, minPixels: 0.6e6, maxDpr: 2, antialias: true, shrooms: 54, fewProps: false }, low: { maxPixels: 1.3e6, minPixels: 0.32e6, maxDpr: 2, antialias: false, shrooms: 24, fewProps: true } };
const STEPS = [1, 0.86, 0.74, 0.64, 0.55, 0.47, 0.4];            // render scale (linear) relative to the tier's ceiling

const DEG = Math.PI / 180, lerp = (a, b, t) => a + (b - a) * t, sat = (x) => Math.min(1, Math.max(0, x)), inv = (a, b, x) => sat((x - a) / (b - a));
const ss = (a, b, x) => { const t = inv(a, b, x); return t * t * (3 - 2 * t); };

function pickTier(quality, adapter) {
  if (quality === 'high' || quality === 'low') return quality;
  const info = adapter?.info || {}; const s = ((info.vendor || '') + ' ' + (info.architecture || '') + ' ' + (info.description || '')).toLowerCase();
  const mobileGpu = /qualcomm|adreno|mali|arm|powervr|imagination|mediatek|samsung|xclipse|apple a\d/.test(s);
  const small = Math.min(screen.width, screen.height) <= 820 && (navigator.maxTouchPoints || 0) > 0;
  return mobileGpu || small ? 'low' : 'high';
}

export async function init(canvas, { quality = 'auto', cubeBox = null, reducedMotion = false, forceWebGL = false } = {}) {
  const adapter = forceWebGL ? null : await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' }).catch(() => null); const tierName = pickTier(quality, adapter); const tier = TIERS[tierName];
  const P = { p: 0, pointer: new THREE.Vector2(), hover: false, statsCb: null, lostCb: null, disposed: false, losses: 0, drips: 0, box: cubeBox, boxDirty: true };      // what the page set: survives a new device
  let E = await boot();

  async function boot() {
    const renderer = new THREE.WebGPURenderer({ canvas, forceWebGL: !adapter, antialias: tier.antialias, alpha: false, powerPreference: 'high-performance' });
    renderer.toneMapping = THREE.NoToneMapping; renderer.outputColorSpace = THREE.LinearSRGBColorSpace;          // straight to the canvas: see tsl.js
    await renderer.init();
    const backend = renderer.backend.isWebGPUBackend ? 'webgpu' : 'webgl2';
    renderer.setClearColor(0xf3ead8, 1);
    const scene = new THREE.Scene(); const camera = new THREE.PerspectiveCamera(20, 1, 0.02, 400);
    const loader = makeLoader(renderer);
    const cubeScene = await loader.load('cube'); if (!cubeScene) { renderer.dispose(); throw new Error('the cube could not be loaded: ' + loader.status.missing.join('; ')); }
    const noise = makeNoiseTexture(256);
    const far = new THREE.RenderTarget(1, 1, {
      minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false,
      samples: tier.antialias ? 4 : 0
    });
    const portal = new THREE.RenderTarget(1, 1);
    const farScene = new THREE.Scene();
    const softScene = new THREE.Scene(), softPaper = new THREE.RenderTarget(1, 1, { depthBuffer: false });
    const bg = makeBackground(noise, far.texture, softPaper.texture); scene.add(bg.paperMesh, bg.tubeMesh, bg.spaceMesh, bg.softMesh);
    const cube = makeCube(cubeScene, portal.texture); scene.add(cube.group);
    const portals = makePortals(); portals.mesh.visible = false; scene.add(portals.mesh);
    const props = makeProps({ few: tier.fewProps }); scene.add(props.group);
    const shrooms = makeShrooms({ count: tier.shrooms }); shrooms.group.visible = false; scene.add(shrooms.group);
    const lamp = makeLamp(); scene.add(lamp.group);

    const S = { t: 0, last: 0, raf: 0, alive: true, w: 0, h: 0, step: 0, ema: 16.7, slow: 0, calm: 0, blockUp: 0, blockLen: 20, triedUpAt: -1e9, frames: 0, acc: 0, ptr: new THREE.Vector2(), world: -1, pixels: 0, base: 1 };
    const UP_ISO = new THREE.Vector3(-1, 2, -1).normalize(), FARV = new THREE.Vector3(-1, 0, -1).normalize(), WY = new THREE.Vector3(0, 1, 0), EYE = new THREE.Vector3(0, 1.012, 0);
    const R_ISO = new THREE.Vector3(1, 0, -1).normalize(), T0 = new THREE.Vector3(); let D0 = 30;      // where the hero lens looks and from how far: from the page's box for the cube (framing())
    const CUBE_LAND = new THREE.Vector3(9.5, 5.2, -(TUNNEL.L + 45)), LAMP_AT = new THREE.Vector3(-7.5, 3.4, -(TUNNEL.L + 22));
    const tgt = new THREE.Vector3(), pos = new THREE.Vector3(), up = new THREE.Vector3(), v = new THREE.Vector3(), lampDir = new THREE.Vector3();
    const INKC = new THREE.Vector3(0.114, 0.086, 0.078), SPACEC = new THREE.Vector3(0.071, 0.047, 0.086);
    const cubeIn = { reduced: reducedMotion, opening: 0, pointer: S.ptr, hover: false, closed: 0, dilate: 0, lampDir, lamp: 0, shade: 1, still: 0 };
    const zOf = (p) => { const e = inv(0.30, TIMELINE.settled, p); return lerp(1.2, -(TUNNEL.L + 9), 1 - Math.pow(1 - e, 1.25)) - 2.5 * inv(TIMELINE.settled, 1, p); };

    function resize(force) { const w = canvas.clientWidth || window.innerWidth, h = canvas.clientHeight || window.innerHeight; if (!force && w === S.w && h === S.h && (S.step === 0 || S.hero === (P.p < 0.21))) return; S.w = w; S.h = h;
      const dpr = Math.min(window.devicePixelRatio || 1, tier.maxDpr); const ceil = Math.min(dpr, Math.sqrt(tier.maxPixels / (w * h))); const floor = Math.min(ceil, Math.sqrt(tier.minPixels / (w * h)));
      S.base = ceil; S.floor = floor; while (S.step > 0 && ceil * STEPS[S.step - 1] <= floor) S.step--;
      const ratio = Math.max(floor, ceil * STEPS[S.step]); S.lowest = ratio <= floor + 1e-6 || S.step === STEPS.length - 1;
      // Below the ceiling, take resolution from the soft paper first, never from the hero's keylines.
      const hero = P.p < 0.21;
      const density = hero ? ceil : ratio;
      S.hero = hero;
      if (hero && S.step > 0) softPaper.setSize(Math.ceil(w*ratio/2), Math.ceil(h*ratio/2));
      renderer.setPixelRatio(density); renderer.setSize(w, h, false); camera.aspect = w / h; U.aspect.value = w / h; S.pixels = Math.round(w * density) * Math.round(h * density);
      // the landing's cube and lamp stand clear of the text in the middle: to the sides on a wide screen, above and below it on a tall one
      // the landing's far cube and lamp stand ABOVE the text (it begins half way down a wide screen, a quarter down a phone): upper right and upper left
      const b = sat((sat(w / h / 1.6) - 0.3) / 0.7); CUBE_LAND.set(lerp(3.2, 9.5, b), lerp(11.5, 5.2, b), -(TUNNEL.L + 45)); LAMP_AT.set(lerp(-2.3, -6.4, b), lerp(7.2, 3.1, b), -(TUNNEL.L + lerp(30, 25, b)));
      if (w < 768) {
        CUBE_LAND.x = -Math.min(3.6, 8.4 * w/h); LAMP_AT.x = Math.min(2.45, 5.8 * w/h);
        if (w > h) { CUBE_LAND.x = -9; LAMP_AT.x = 6; }
      }
      far.setSize(Math.ceil(w*ceil/4), Math.ceil(h*ceil/4));
      bg.uniforms.farStep.value.set(1 / far.width, 1 / far.height);
      P.boxDirty = true; }
    // The hero's framing from the page's box: the mark's square (side `size`, middle (cx, cy), CSS pixels of the canvas). In the mark the contour
    // is 0.821 of the square wide (3.1 m of cube and contour, seen from the isometric view) and the pupil sits 0.2254 of it above its middle.
    function framing() { P.boxDirty = false; const w = S.w, h = S.h; const bx = P.box && P.box.size > 0 ? P.box : { cx: w / 2, cy: 0.42 * h, size: 0.37 * h };
      bg.uniforms.textY.value = 0.5 - bx.tagline / h;
      if (!Number.isFinite(bg.uniforms.textY.value)) bg.uniforms.textY.value = -0.28;
      const ppm = 0.80 * bx.size / 3.1; D0 = h / (2 * Math.tan(10 * DEG) * ppm);
      T0.copy(EYE).addScaledVector(R_ISO, -(bx.cx - w / 2) / ppm).addScaledVector(UP_ISO, -(h / 2 - (bx.cy - 0.27 * bx.size)) / ppm); }
    // the adaptive resolution: frame time in, render scale out
    function adapt(dtMs, now) { if (dtMs > 250) return;         // (a tab that slept)
      S.ema += (dtMs - S.ema) * 0.08;
      if (S.ema > 20 && !S.lowest) { S.slow += dtMs; S.calm = 0; if (S.slow > 330) { if (now - S.triedUpAt < 3000) { S.blockUp = now + S.blockLen * 1000; S.blockLen = Math.min(240, S.blockLen * 2); } S.step++; S.slow = 0; S.ema = 16.7; resize(true); } }
      else if (S.ema < 17.6 && S.step > 0 && now > S.blockUp) { S.slow = 0; S.calm += dtMs; if (S.calm > 4000) { S.step--; S.calm = 0; S.triedUpAt = now; S.ema = 16.7; resize(true); } }
      else { S.slow = Math.max(0, S.slow - dtMs * 0.5); if (S.ema >= 17.6) S.calm = 0; } }

    // Reduced motion: snapshot only the outgoing pose, then cross-fade it over the next one.
    // The GPU can sleep while the page is stationary.
    const still = reducedMotion ? document.createElement('canvas') : null;
    if (still) {
      still.setAttribute('aria-hidden', 'true');
      still.className = 'still-layer';
      canvas.after(still);
    }
    let lastPose = -1, lastFade = -1, loaded = false;
    function renderStill() {
      const first = ss(TIMELINE.hero - 0.035, TIMELINE.hero + 0.035, P.p);
      const second = ss(TIMELINE.landing - 0.035, TIMELINE.landing + 0.035, P.p);
      const pose = second > 0 ? 1 : first > 0 ? 0.53 : 0;
      const fade = second > 0 ? second : first;
      const outgoing = fade > 0 && fade < 1 ? (second > 0 ? 0.53 : 0) : -1;
      if (P.boxDirty || lastPose !== pose || lastFade !== outgoing || loaded !== loader.status.done) {
        if (outgoing >= 0) {
          draw(outgoing, 0, 0);
          still.width = canvas.width; still.height = canvas.height;
          still.getContext('2d').drawImage(canvas, 0, 0);
        }
        draw(pose, 0, 0);
        lastPose = pose; lastFade = outgoing; loaded = loader.status.done; P.boxDirty = false;
      }
      const opacity = outgoing < 0 ? '0' : String(1 - fade);
      if (still.style.opacity !== opacity) still.style.opacity = opacity;
    }
    function frame(now) {
      if (!S.alive) return;
      S.raf = requestAnimationFrame(frame);
      resize(false);
      if (reducedMotion) { renderStill(); return; }
      const dtMs = S.last ? now - S.last : 16.7; S.last = now;
      const dt = Math.min(0.1, Math.max(0, dtMs / 1000)); S.t += dt;
      adapt(dtMs, now);
      S.ptr.lerp(P.pointer, Math.min(1, dt * 5));
      if (P.p > 0.266 && P.p < TIMELINE.swap) {
        portal.setSize(canvas.width, canvas.height);
        draw(P.p, S.t, 0, true);
      }
      draw(P.p, S.t, dt);
      S.frames++; S.acc += dtMs;
      if (S.acc >= 1000) {
        const fps = S.frames * 1000 / S.acc, inf = renderer.info.render;
        P.statsCb?.({ backend, fps, ms: 1000 / fps, calls: inf.drawCalls ?? inf.calls,
          triangles: inf.triangles, scale: STEPS[S.step], pixels: S.pixels, tier: tierName, lowest: S.lowest });
        S.frames = 0; S.acc = 0;
      }
    }

    function draw(p, t, dt, throughEye = false) {
      const world = !throughEye && p < TIMELINE.swap ? 0 : 1;
      cube.group.visible = !throughEye;
      cubeIn.opening = 0;
      if (world !== S.world) { S.world = world; bg.paperMesh.visible = world === 0; if (world === 0) { bg.tubeMesh.visible = false; bg.spaceMesh.visible = false; portals.mesh.visible = false; shrooms.group.visible = false; } }
      cubeIn.hover = P.hover; cubeIn.closed = 0; cubeIn.dilate = 0; cubeIn.lamp = 0; cubeIn.shade = 1; cubeIn.still = 0;
      if (world === 0) {
        // ---------------------------------------------------------- HERO and the way into the eye
        const rise = ss(0.12, 0.295, p); const el = lerp(35.264, 89.2, rise) * DEG;
        const k = inv(0.15, TIMELINE.swap, p); const e = lerp(k, k * k * (3 - 2 * k), 0.6);
        if (P.boxDirty) framing();
        const dist = Math.exp(lerp(Math.log(D0), Math.log(0.18 / Math.hypot(camera.aspect, 1)), e)) * (1 - 0.03 * ss(0.02, 0.14, p));
        camera.fov = lerp(20, 56, ss(0.16, 0.34, p)); camera.near = Math.max(0.01, Math.min(2, dist * 0.2)); camera.far = dist + 80;
        tgt.copy(T0).lerp(EYE, ss(TIMELINE.rise, 0.25, p));
        pos.set(Math.cos(el) * Math.SQRT1_2, Math.sin(el), Math.cos(el) * Math.SQRT1_2).multiplyScalar(dist).add(tgt);
        up.copy(WY).lerp(FARV, ss(0.5, 0.95, rise)).normalize();
        camera.position.copy(pos); camera.up.copy(up); camera.lookAt(tgt);
        // the cube: a slow sway of 6 degrees, breathing on the downbeat; both die away as the lens goes in
        const calm = 1 - ss(0.12, 0.265, p);
        cube.group.position.set(0, 0, 0); cube.group.rotation.set(0, 3 * DEG * Math.sin(t * 2 * Math.PI / 9.5) * calm, 0);
        cubeIn.dilate = 0.4 * ss(0.265, 0.35, p); cubeIn.opening = ss(0.266, 0.345, p); cubeIn.still = 1 - calm;
        U.pointer.value.copy(S.ptr); U.fog.value = 0; U.amb.value = 0.66; U.key.value = 0.40; U.lamp.value = 0; U.haze.value = 0.24;
        // the shadow on the paper, under the cube
        camera.updateMatrixWorld(); camera.updateProjectionMatrix();
        v.set(0, -3.4, 0).project(camera); bg.uniforms.shadow.value.set(v.x * 0.5 * camera.aspect, v.y * 0.5, 2.1 / (2 * dist * Math.tan(camera.fov * DEG / 2))); bg.uniforms.shadowK.value = 1 - ss(0.10, 0.22, p);
        if (props.group.parent !== farScene) farScene.add(props.group);
        bg.uniforms.farMix.value = 0.8 * (1 - ss(0.10, 0.205, p));
        if (bg.uniforms.farMix.value > 0) {
          props.group.visible = true;
          props.updateHero(t, p, S.ptr, camera, S.w < 768);
          U.dim.value = 0;
          renderer.setRenderTarget(far);
          renderer.setClearColor(0, 0);
          renderer.render(farScene, camera);
          renderer.setRenderTarget(null);
          renderer.setClearColor(0xf3ead8, 1);
        }
        if (lamp.group.visible) lamp.update(t, 0, LAMP_AT);
      } else {
        // ---------------------------------------------------------- the TUBE and the LANDING
        const z = zOf(p); const e = inv(0.30, TIMELINE.settled, p); const out = ss(TIMELINE.landing - 0.05, TIMELINE.settled, p);
        camera.fov = lerp(62, 50, ss(0.60, TIMELINE.settled, p)); camera.near = 0.05; camera.far = 260;
        const straight = S.w < 768 || reducedMotion;
        camera.position.set(straight ? 0 : 0.10 * S.ptr.x, straight ? 0 : 0.08 * S.ptr.y, z); camera.up.set(0, 1, 0);
        if (straight) camera.rotation.set(0,0,0); else camera.rotation.set(0.03 * S.ptr.y, -0.045 * S.ptr.x, 0.22 * Math.sin(e * 2.6) * (1 - out), 'YXZ');
        
        const inTube = z > -(TUNNEL.L + 0.5); bg.tubeMesh.visible = inTube; bg.spaceMesh.visible = !inTube; portals.mesh.visible = inTube; shrooms.group.visible = inTube; if (inTube) shrooms.update(t, z);
        if (props.group.parent !== scene) scene.add(props.group);
        props.group.visible = p < TIMELINE.landing + 0.03; if (props.group.visible) props.updateTunnel(t, p, zOf);
        // the cube, far off in space: eye shut, turning slowly; it comes out of the dark as the tube ends
        cube.group.position.copy(CUBE_LAND); cube.group.rotation.set(S.w < 768 ? 0.94 : 0.75, -0.76 + 0.32 * Math.sin(t * 0.19), 0.09);
        cubeIn.closed = 1; cubeIn.still = 0.6; cubeIn.shade = 0.93 * ss(0.58, TIMELINE.landing + 0.02, p); cubeIn.lamp = out;
        lamp.update(t, ss(0.55, TIMELINE.landing, p), LAMP_AT); lampDir.copy(LAMP_AT).sub(CUBE_LAND).normalize();
        U.haze.value = 0; U.fog.value = 1 - out; U.far.value.copy(INKC).lerp(SPACEC, ss(0.60, TIMELINE.landing, p)); U.amb.value = lerp(0.5, 0.2, out); U.key.value = lerp(0.5, 0.05, out);
        camera.updateMatrixWorld(); camera.updateProjectionMatrix();
      }
      // the lens' axes and half-angles (the tube's rays), the clock, the ink and the dimming
      const m = camera.matrixWorld.elements; U.camR.value.set(m[0], m[1], m[2]); U.camU.value.set(m[4], m[5], m[6]); U.camF.value.set(-m[8], -m[9], -m[10]);
      const th = Math.tan(camera.fov * DEG / 2); U.tan.value.set(th * camera.aspect, th); U.time.value = t;
      U.ink.value = 0;
      U.dim.value = ss(TIMELINE.cardIn, TIMELINE.cardIn + 0.03, p) * (1 - ss(TIMELINE.cardOut - 0.03, TIMELINE.cardOut, p));
      const soft = world === 0 && S.hero && S.step > 0;
      bg.softMesh.visible = soft;
      if (soft) {
        if (bg.paperMesh.parent !== softScene) softScene.add(bg.paperMesh);
        renderer.setRenderTarget(softPaper);
        renderer.render(softScene, camera);
        renderer.setRenderTarget(null);
      } else if (bg.paperMesh.parent !== scene) scene.add(bg.paperMesh);
      if (!throughEye) {
        while (P.drips > 0) { P.drips--; cube.dripFall(); }
        cube.group.scale.setScalar(cube.update(dt, t, cubeIn));
      } else renderer.setRenderTarget(portal);
      renderer.render(scene, camera);
      if (throughEye) renderer.setRenderTarget(null);
    }

    // a lost device: make everything again ONCE; a second loss, or a failure to come back, goes to the page (onLost)
    renderer.onDeviceLost = (info) => { if (!S.alive || P.disposed) return; S.alive = false; cancelAnimationFrame(S.raf); P.losses++;
      const give = (why) => { try { canvas.dispatchEvent(new CustomEvent('baku-gl-lost', { detail: why })); } catch (e) { /* no DOM */ } if (P.lostCb) P.lostCb(why); };
      if (P.losses > 1) { give('the GPU device was lost twice: ' + (info && info.message || '')); return; }
      Promise.resolve().then(async () => { try { dispose(); E = await boot(); } catch (e) { give('the GPU device was lost and could not be made again: ' + (e && e.message || e)); } }); };

    function dispose() { S.alive = false; cancelAnimationFrame(S.raf); still?.remove(); far.dispose(); portal.dispose(); softPaper.dispose(); try { cube.dispose(); portals.dispose(); props.dispose(); shrooms.dispose(); lamp.dispose(); noise.dispose(); for (const m of [bg.paperMesh, bg.tubeMesh, bg.spaceMesh, bg.softMesh]) { m.geometry.dispose(); m.material.dispose(); } renderer.dispose(); } catch (e) { /* the device may be gone */ } }

    // the first picture: cube and paper. Then the rest streams in.
    resize(true); S.last = 0; frame(performance.now());
    await new Promise((r) => requestAnimationFrame(() => r()));
    const rest = (async () => { const [a, b, c] = await Promise.all([loader.load('props'), loader.load('shrooms'), loader.load('lamp')]); if (!S.alive) return;
      try { if (a) props.setAll(a); } catch (e) { loader.status.missing.push('props: ' + e.message); }
      try { if (b) shrooms.setAll(b); } catch (e) { loader.status.missing.push('shrooms: ' + e.message); }
      try { if (c) lamp.set(c); } catch (e) { loader.status.missing.push('lamp: ' + e.message); }
      loader.status.done = true; })();
    return { dispose, backend, renderer, scene, camera, state: S, status: loader.status, rest };
  }

  const api = {
    setProgress(p) { P.p = sat(+p || 0); },
    releasePointer() { P.pointer.set(0, 0); },
    setPointer(x, y) { P.pointer.set(Math.max(-1, Math.min(1, +x || 0)), Math.max(-1, Math.min(1, +y || 0))); },
    setCubeBox(box) { P.box = box || null; P.boxDirty = true; },
    setInstallHover(on) { P.hover = !reducedMotion && !!on; },
    dripFall() { if (reducedMotion) return; P.drips = Math.min(2, P.drips + 1); },
    onStats(cb) { P.statsCb = typeof cb === 'function' ? cb : null; },
    onLost(cb) { P.lostCb = typeof cb === 'function' ? cb : null; },
    dispose() { P.disposed = true; E.dispose(); },
    // not part of the contract; for the checks: what is loaded, the tier, the timeline
    _debug: { get engine() { return E; }, TIMELINE, tier: tierName, adapter: adapter?.info || null },
  };
  return api;
}
