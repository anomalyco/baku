// One TSL scene for WebGPU and WebGL2. The page owns the hero box and smoothed timeline.
// Hero props render directly into the scene. During the eye transition the
// iris samples the live tunnel; inside, the optical printer runs only for the dive.
import { makePrism } from './prism.js';
import { THREE, U, makeNoiseTexture } from './tsl.js';
import { makeBackground, TUNNEL } from './background.js';
import { makeMushroom, EYE_Y, EYE_Z } from './mushroom.js';
import { makePortals } from './tunnel.js';
import { makeProps } from './props.js';
import { makeShrooms } from './shrooms.js';
import { makeLamp } from './lamp.js';
import { makeLoader } from './assets.js';

// One continuous timeline across 180svh of native travel.
export const TIMELINE = { rise: 0, hero: 0.333, irisFull: 0.294, cardIn: 0.383, swap: 0.36, cardOut: 0.667, landing: 0.733, settled: 0.78 };
const PUPIL = 0.223;
const TIERS = { high: { maxPixels: 3.2e6, minPixels: 0.6e6, maxDpr: 2, antialias: true, shrooms: 54, fewProps: false }, low: { maxPixels: 1.3e6, minPixels: 0.32e6, maxDpr: 2, antialias: false, shrooms: 24, fewProps: true } };
const STEPS = [1, 0.86, 0.74, 0.64, 0.55, 0.47, 0.4];            // render scale (linear) relative to the tier's ceiling

const DEG = Math.PI / 180, lerp = (a, b, t) => a + (b - a) * t, sat = (x) => Math.min(1, Math.max(0, x)), inv = (a, b, x) => sat((x - a) / (b - a));
const ss = (a, b, x) => { const t = inv(a, b, x); return t * t * (3 - 2 * t); };

function pickTier(quality) {
  if (quality === 'high' || quality === 'low') return quality;
  const smallTouch = Math.min(screen.width, screen.height) <= 820 && navigator.maxTouchPoints > 0;
  const constrained = navigator.deviceMemory <= 2 || navigator.hardwareConcurrency <= 4;
  return navigator.userAgentData?.mobile || smallTouch || constrained ? 'low' : 'high';
}

export async function init(canvas, { quality = 'auto', heroBox = null, reducedMotion = false, forceWebGL = false } = {}) {
  // Three requests an adapter itself and falls back automatically. Don't
  // serialise an extra GPU round trip before the first fetch.
  const tierName = pickTier(quality), tier = TIERS[tierName];
  const P = { p: 0, pointer: new THREE.Vector2(), hover: false, statsCb: null, lostCb: null, disposed: false, losses: 0, drips: 0, box: heroBox, boxDirty: true };      // what the page set: survives a new device
  let E = await boot();

  async function boot() {
    const renderer = new THREE.WebGPURenderer({ canvas, forceWebGL: forceWebGL || !navigator.gpu, antialias: tier.antialias, alpha: false, powerPreference: 'high-performance' });
    renderer.toneMapping = THREE.NoToneMapping; renderer.outputColorSpace = THREE.LinearSRGBColorSpace;          // straight to the canvas: see tsl.js
    const loader = makeLoader();
    const [, model] = await Promise.all([renderer.init(), loader.load('mushroom')]);
    const backend = renderer.backend.isWebGPUBackend ? 'webgpu' : 'webgl2';
    renderer.setClearColor(0xf3ead8, 1);
    const scene = new THREE.Scene(); const camera = new THREE.PerspectiveCamera(20, 1, 0.02, 400);
    if (!model) { renderer.dispose(); throw new Error('the mushroom could not be loaded: ' + loader.status.missing.join('; ')); }
    const noise = makeNoiseTexture(128);
    const portal = new THREE.RenderTarget(1, 1);
    // Reduced motion bypasses both feedback and colour separation entirely.
    const prism = reducedMotion ? null : makePrism(portal);
    const softScene = new THREE.Scene(), softPaper = new THREE.RenderTarget(1, 1, { depthBuffer: false });
    const bg = makeBackground(noise, softPaper.texture); scene.add(bg.paperMesh, bg.tubeMesh, bg.spaceMesh, bg.softMesh);
    const hero = makeMushroom(model, loader.textures.get('spots'), portal.texture, noise);
    scene.add(hero.group);
    const portals = makePortals(); portals.mesh.visible = false; scene.add(portals.mesh);
    const props = makeProps(); scene.add(props.group);
    const shrooms = makeShrooms({ count: tier.shrooms }); shrooms.group.visible = false; scene.add(shrooms.group);
    const lamp = makeLamp(); scene.add(lamp.group);

    const S = { t: 0, last: 0, raf: 0, alive: true, w: 0, h: 0, step: 0, ema: 16.7, slow: 0, calm: 0, blockUp: 0, blockLen: 20, triedUpAt: -1e9, frames: 0, acc: 0, ptr: new THREE.Vector2(), world: -1, pixels: 0, base: 1 };
    // A long lens gives the 512-box master its near-orthographic silhouette
    // while preserving real parallax when the cap turns and the camera dives.
    const T0 = new THREE.Vector3(), EYE = new THREE.Vector3(0, EYE_Y, EYE_Z);
    let D0 = 30;
    const FAR_HERO = new THREE.Vector3(9.5, 5.2, -(TUNNEL.L + 45)), LAMP_AT = new THREE.Vector3(-7.5, 3.4, -(TUNNEL.L + 22));
    const tgt = new THREE.Vector3(), v = new THREE.Vector3();
    const INKC = new THREE.Vector3(0.114, 0.086, 0.078), SPACEC = new THREE.Vector3(0.071, 0.047, 0.086);
    const state = { reduced: reducedMotion, opening: 0, pointer: new THREE.Vector2(), hover: false, landing: false, dilate: 0, shade: 1, still: 0 };
    const zOf = (p) => { const e = inv(0.30, TIMELINE.settled, p); return lerp(1.2, -(TUNNEL.L + 9), 1 - Math.pow(1 - e, 1.25)) - 2.5 * inv(TIMELINE.settled, 1, p); };

    let sizeDirty = true;
    const geometryObserver = new ResizeObserver(() => { sizeDirty = true; wake(); });
    geometryObserver.observe(canvas);
    function resize(force) {
      if (!force && !sizeDirty && (!S.step || S.hero === (P.p < 0.21))) return;
      sizeDirty = false; const w = canvas.clientWidth || window.innerWidth, h = canvas.clientHeight || window.innerHeight; if (!force && w === S.w && h === S.h && (S.step === 0 || S.hero === (P.p < 0.21))) return; S.w = w; S.h = h;
      const dpr = Math.min(window.devicePixelRatio || 1, tier.maxDpr); const ceil = Math.min(dpr, Math.sqrt(tier.maxPixels / (w * h))); const floor = Math.min(ceil, Math.sqrt(tier.minPixels / (w * h)));
      S.base = ceil; S.floor = floor; while (S.step > 0 && ceil * STEPS[S.step - 1] <= floor) S.step--;
      const ratio = Math.max(floor, ceil * STEPS[S.step]); S.lowest = ratio <= floor + 1e-6 || S.step === STEPS.length - 1;
      // Below the ceiling, take resolution from the soft paper first, never from the hero's keylines.
      const onPaper = P.p < 0.21;
      const density = onPaper ? ceil : ratio;
      S.hero = onPaper;
      if (onPaper && S.step > 0) softPaper.setSize(Math.ceil(w*ratio/2), Math.ceil(h*ratio/2));
      renderer.setPixelRatio(density); renderer.setSize(w, h, false); camera.aspect = w / h; U.aspect.value = w / h; S.pixels = Math.round(w * density) * Math.round(h * density);
      // the landing's far mushroom and lamp stand ABOVE the text (it begins half way down a wide screen, a quarter down a phone): upper right and upper left
      const b = sat((sat(w / h / 1.6) - 0.3) / 0.7); FAR_HERO.set(lerp(3.2, 9.5, b), lerp(11.5, 5.2, b), -(TUNNEL.L + 45)); LAMP_AT.set(lerp(-2.3, -6.4, b), lerp(7.2, 3.1, b), -(TUNNEL.L + lerp(30, 25, b)));
      if (w < 768) {
        FAR_HERO.x = -Math.min(3.6, 8.4 * w/h); LAMP_AT.x = Math.min(2.45, 5.8 * w/h);
        if (w > h) { FAR_HERO.x = -9; LAMP_AT.x = 6; }
      }
      P.boxDirty = true; }
    // Fit the mascot and its strokes into the DOM square on every device.
    function framing() { P.boxDirty = false; const w = S.w, h = S.h; const bx = P.box && P.box.size > 0 ? P.box : { cx: w / 2, cy: 0.42 * h, size: 0.37 * h };
      bg.uniforms.center.value.set(0.5 - bx.cy / h + bx.size * 0.05 / h, bx.size / h);
      bg.uniforms.margin.value = w < 768 ? 0 : 1;
      // Measure the actual HTML column. Protect short screens, where the pill
      // can occupy almost the entire width and a fixed 70vw mask would miss it.
      bg.uniforms.plate.value.set(
        Math.max(w * 0.35, (bx.textWidth || 0) * 0.54) / h,
        Math.max(h * 0.21, (bx.textHeight || 0) * 0.60) / h,
        0.5 - (bx.textCenter ?? h * 0.78) / h
      );
      bg.uniforms.textY.value = 0.5 - bx.tagline / h;
      if (!Number.isFinite(bg.uniforms.textY.value)) bg.uniforms.textY.value = -0.28;
      const ppm = bx.size / 4;
      D0 = h / (2 * Math.tan(4.5 * DEG) * ppm);
      T0.set((w/2 - bx.cx)/ppm, (bx.cy - h/2)/ppm, 0);
      props.setFrame(bx.cy/h, bx.size/h);
    }
    // the adaptive resolution: frame time in, render scale out
    function adapt(dtMs, now) { if (dtMs > 100 || dtMs < 1) return;         // (a tab that slept)
      S.ema += (dtMs - S.ema) * 0.08;
      if (S.ema > 18.4 && !S.lowest) { S.slow += dtMs; S.calm = 0; if (S.slow > 230) { if (now - S.triedUpAt < 3000) { S.blockUp = now + S.blockLen * 1000; S.blockLen = Math.min(240, S.blockLen * 2); } S.step++; S.slow = 0; S.ema = 16.7; resize(true); } }
      else if (S.ema < 17.1 && S.step > 0 && now > S.blockUp) { S.slow = 0; S.calm += dtMs; if (S.calm > 4000) { S.step--; S.calm = 0; S.triedUpAt = now; S.ema = 16.7; resize(true); } }
      else { S.slow = Math.max(0, S.slow - dtMs * 0.5); if (S.ema >= 17.6) S.calm = 0; } }

    // Reduced motion: snapshot only the outgoing pose, then cross-fade it over the next one.
    // The GPU can sleep while the page is stationary.
    const still = reducedMotion ? document.createElement('canvas') : null;
    if (still) {
      still.setAttribute('aria-hidden', 'true');
      still.className = 'still-layer';
      canvas.after(still);
    }
    const stats = { backend, tier: tierName, fps: 0, ms: 0, calls: 0, triangles: 0, scale: 1, pixels: 0, lowest: false };
    const samples = [{...stats}, {...stats}];
    let sample = 0;
    let lastPose = -1, lastFade = -1, loaded = -1;
    function renderStill() {
      const first = ss(TIMELINE.hero - 0.035, TIMELINE.hero + 0.035, P.p);
      const second = ss(TIMELINE.landing - 0.035, TIMELINE.landing + 0.035, P.p);
      const pose = second > 0 ? 1 : first > 0 ? 0.53 : 0;
      const fade = second > 0 ? second : first;
      const outgoing = fade > 0 && fade < 1 ? (second > 0 ? 0.53 : 0) : -1;
      if (P.boxDirty || lastPose !== pose || lastFade !== outgoing || loaded !== loader.status.loaded.length) {
        if (outgoing >= 0) {
          draw(outgoing, 0, 0);
          still.width = canvas.width; still.height = canvas.height;
          still.getContext('2d').drawImage(canvas, 0, 0);
        }
        draw(pose, 0, 0);
        lastPose = pose; lastFade = outgoing; loaded = loader.status.loaded.length; P.boxDirty = false;
      }
      const opacity = outgoing < 0 ? '0' : String(1 - fade);
      if (still.style.opacity !== opacity) still.style.opacity = opacity;
    }
    const jobs = [];
    let onScreen = true, compiling = false;
    function wake() {
      if (S.alive && !S.raf && onScreen && !document.hidden) S.raf = requestAnimationFrame(frame);
    }
    function visibility() {
      if (onScreen && !document.hidden) {
        S.last = 0;
        wake(); drain();
      } else {
        cancelAnimationFrame(S.raf); S.raf = 0;
        prism?.reset();
      }
    }
    const observer = new IntersectionObserver(entries => {
      const visible = entries[0].isIntersecting;
      if (onScreen !== visible) { onScreen = visible; visibility(); }
    });
    observer.observe(canvas);
    document.addEventListener('visibilitychange', visibility);
    function frame(now) {
      S.raf = 0;
      if (!S.alive || !onScreen || document.hidden) return;
      if (!reducedMotion) wake();
      resize(false);
      if (reducedMotion) { renderStill(); return; }
      const dtMs = S.last ? Math.max(0, now - S.last) : 16.7; S.last = now;
      const dt = Math.min(0.1, Math.max(0, dtMs / 1000)); S.t += dt;
      adapt(dtMs, now);
      S.ptr.lerp(P.pointer, Math.min(1, dt * 5));
      if (P.p > PUPIL && P.p < TIMELINE.swap) {
        portal.setSize(canvas.width, canvas.height);
        draw(P.p, S.t, 0, true);
      }
      draw(P.p, S.t, dt);
      S.frames++; S.acc += dtMs;
      if (S.acc >= 1000) {
        const fps = S.frames * 1000 / S.acc, inf = renderer.info.render;
        const current = samples[sample ^= 1];
        current.fps = fps; current.ms = 1000 / fps;
        current.calls = inf.drawCalls ?? inf.calls; current.triangles = inf.triangles;
        current.scale = STEPS[S.step]; current.pixels = S.pixels; current.lowest = S.lowest;
        P.statsCb?.(current);
        S.frames = 0; S.acc = 0;
      }
    }

    function draw(p, t, dt, throughEye = false) {
      const world = !throughEye && p < TIMELINE.swap ? 0 : 1;
      bg.uniforms.dive.value = ss(0.076, 0.221, p);
      bg.uniforms.sky.value = ss(0.638, 0.768, p);
      // The text card owns its scrim. Every pass uses constant exposure.
      hero.group.visible = !throughEye && (world === 0 || p > 0.615);
      state.opening = 0;
      if (world !== S.world) { S.world = world; bg.paperMesh.visible = world === 0; if (world === 0) { bg.tubeMesh.visible = false; bg.spaceMesh.visible = false; portals.mesh.visible = false; shrooms.group.visible = false; } }
      state.hover = P.hover;
      state.landing = world === 1; state.dilate = 0; state.shade = 1; state.still = 0;
      if (world === 0) {
        // ---------------------------------------------------------- HERO and the way into the eye
        if (P.boxDirty) framing();
        const k = inv(0, TIMELINE.swap, p);
        const e = 0.18*k + 0.82*ss(0.078, TIMELINE.swap, p);
        const dist = Math.exp(lerp(Math.log(D0 - EYE_Z), Math.log(0.158 / Math.hypot(camera.aspect, 1)), e));
        const settle = ss(0.04,0.175,p);
        camera.fov = lerp(9, 48, ss(0.155, 0.33, p));
        camera.near = Math.max(0.003, Math.min(1, dist*0.12)); camera.far = dist+80;
        tgt.copy(T0).lerp(EYE,ss(0,0.215,p));
        camera.position.set(tgt.x, tgt.y, dist+EYE_Z);
        camera.up.set(0,1,0); camera.rotation.set(0,0,0);
        const idle = reducedMotion ? 0 : 1-settle;
        hero.group.position.set(0, 0.038*Math.sin(t*1.04)*idle, 0);
        hero.group.rotation.set(0.041*Math.sin(t*0.84)*idle,
          (0.112*Math.sin(t*0.68)+S.ptr.x*0.052)*idle,0.031*Math.sin(t*0.66)*idle);
        state.dilate = ss(PUPIL,0.33,p); state.opening = ss(PUPIL,0.326,p); state.still = settle;
        state.pointer.copy(S.ptr);
        if (P.tracking && P.box) {
          state.pointer.y += 2*(P.box.cy - 76/512 * P.box.size)/S.h - 1;
          state.pointer.multiplyScalar(1.55);
        }
        U.pointer.value.copy(S.ptr); U.fog.value = 0; U.amb.value = 0.76; U.key.value = 0.36; U.lamp.value = 0;
        camera.updateMatrixWorld(); camera.updateProjectionMatrix();
        v.set(0, -1.78, 0).project(camera);
        bg.uniforms.shadow.value.set(v.x*0.5*camera.aspect, v.y*0.5, 1.36/(2*dist*Math.tan(camera.fov*DEG/2)));
        bg.uniforms.shadowK.value = 1 - ss(0.04,0.14,p);
        props.group.visible = p < 0.207;
        if (props.group.visible) props.updateHero(t,p,S.ptr,camera,S.w < 768);
        if (lamp.group.visible) lamp.update(t, 0, LAMP_AT);
      } else {
        // ---------------------------------------------------------- the TUBE and the LANDING
        const z = zOf(p); const e = inv(0.30, TIMELINE.settled, p); const out = ss(TIMELINE.landing - 0.05, TIMELINE.settled, p);
        camera.fov = lerp(62, 50, ss(0.60, TIMELINE.settled, p)); camera.near = 0.05; camera.far = 260;
        const straight = S.w < 768 || reducedMotion;
        camera.position.set(straight ? 0 : 0.10 * S.ptr.x, straight ? 0 : 0.08 * S.ptr.y, z); camera.up.set(0, 1, 0);
        if (straight) camera.rotation.set(0,0,0); else camera.rotation.set(0.03 * S.ptr.y, -0.045 * S.ptr.x, 0.22 * Math.sin(e * 2.6) * (1 - out), 'YXZ');
        
        const inTube = z > -(TUNNEL.L + 0.5); bg.tubeMesh.visible = inTube; bg.spaceMesh.visible = !inTube; portals.mesh.visible = inTube; shrooms.group.visible = inTube; if (inTube) shrooms.update(t, z);
        props.group.visible = p < TIMELINE.landing + 0.03; if (props.group.visible) props.updateTunnel(t, p, zOf);
        // The mascot sits off the optical axis, particularly on phones.
        // Face the actual lens position so the cap never exposes its underside.
        hero.group.position.copy(FAR_HERO);
        hero.group.position.y += 0.12 * Math.sin(t*0.62);
        hero.group.lookAt(camera.position);
        state.still = 1;
        state.shade = ss(0.58,0.727,p);
        lamp.update(t,ss(0.55,TIMELINE.landing,p),LAMP_AT);
        U.fog.value = 1 - out; U.far.value.copy(INKC).lerp(SPACEC, ss(0.60, TIMELINE.landing, p)); U.amb.value = lerp(0.5, 0.2, out); U.key.value = lerp(0.5, 0.05, out);
        camera.updateMatrixWorld(); camera.updateProjectionMatrix();
      }
      // Lens axes, clock and scrim falloff.
      const m = camera.matrixWorld.elements; U.camR.value.set(m[0], m[1], m[2]); U.camU.value.set(m[4], m[5], m[6]); U.camF.value.set(-m[8], -m[9], -m[10]);
      const th = Math.tan(camera.fov * DEG / 2); U.tan.value.set(th * camera.aspect, th); U.time.value = t;
      const soft = world === 0 && S.hero && S.step > 0;
      bg.softMesh.visible = soft;
      if (soft) {
        if (bg.paperMesh.parent !== softScene) softScene.add(bg.paperMesh);
        renderer.setRenderTarget(softPaper);
        renderer.render(softScene, camera);
        renderer.setRenderTarget(null);
      } else if (bg.paperMesh.parent !== scene) scene.add(bg.paperMesh);
      if (!throughEye) {
        while (P.drips > 0) { P.drips--; hero.dripFall(); }
        if (hero.group.visible) hero.group.scale.setScalar(hero.update(dt,t,state) * (state.landing ? 0.93 : 1));
      } else renderer.setRenderTarget(portal);
      if (prism && !throughEye && world === 1 && p < 0.75) {
        portal.setSize(canvas.width, canvas.height);
        renderer.setRenderTarget(portal);
        renderer.render(scene, camera);
        prism.draw(renderer, camera, dt, ss(0.36,0.408,p) * (1 - ss(0.67,0.75,p)));
      } else {
        prism?.reset();
        if (!throughEye) renderer.setRenderTarget(null);
        renderer.render(scene, camera);
        if (throughEye) renderer.setRenderTarget(null);
      }
    }

    // a lost device: make everything again ONCE; a second loss, or a failure to come back, goes to the page (onLost)
    renderer.onDeviceLost = (info) => { if (!S.alive || P.disposed) return; S.alive = false; cancelAnimationFrame(S.raf); P.losses++;
      const give = (why) => { try { canvas.dispatchEvent(new CustomEvent('baku-gl-lost', { detail: why })); } catch (e) { /* no DOM */ } if (P.lostCb) P.lostCb(why); };
      if (P.losses > 1) { give('the GPU device was lost twice: ' + (info && info.message || '')); return; }
      Promise.resolve().then(async () => { try { dispose(); E = await boot(); } catch (e) { give('the GPU device was lost and could not be made again: ' + (e && e.message || e)); } }); };

    function dispose() {
      geometryObserver.disconnect(); observer.disconnect();
      document.removeEventListener('visibilitychange', visibility);
      loader.dispose();
      S.alive = false; cancelAnimationFrame(S.raf); still?.remove(); portal.dispose(); prism?.dispose(); softPaper.dispose(); try { hero.dispose(); portals.dispose(); props.dispose(); shrooms.dispose(); lamp.dispose(); noise.dispose(); for (const m of [bg.paperMesh, bg.tubeMesh, bg.spaceMesh, bg.softMesh]) { m.geometry.dispose(); m.material.dispose(); } renderer.dispose(); } catch (e) { /* the device may be gone */ } }

    // Compile on the matching target, one program per idle frame. Never
    // leave a render target bound while waiting for the next frame.
    async function drain() {
      if (reducedMotion || compiling || !jobs.length) return;
      compiling = true;
      try {
        while (jobs.length && S.alive) {
          await new Promise(resolve => requestAnimationFrame(resolve));
          if (!S.alive || !onScreen || document.hidden) break;
          const [mesh, target, parent = null] = jobs.shift();
          if ((P.p > PUPIL && target !== null) || P.p >= 0.62) continue;
          const visible = mesh.visible, culled = mesh.frustumCulled;
          let promise;
          try {
            mesh.visible = true; mesh.frustumCulled = false;
            renderer.setRenderTarget(target);
            promise = renderer.compileAsync(mesh, camera, parent);
          } finally {
            renderer.setRenderTarget(null);
            mesh.frustumCulled = culled; mesh.visible = visible;
          }
          await promise;
        }
      } catch (error) { console.warn('Precompile:', error); }
      finally { compiling = false; }
    }

    // Hero first; stream the tunnel on first input and the landing on approach.
    let diveTask, landingTask;
    const heroTask = async () => {
      const models = await loader.load('props');
      if (models && S.alive) {
        props.setAll(models, loader.textures);
        for (const item of props.items) jobs.push([item.body, portal, scene]);
        wake(); drain();
      }
      loader.status.heroReady = true;
    };
    const startDive = async () => {
      const load = loader.load('shrooms');
      if (!tier.fewProps) {
        const extras = await loader.load('extras');
        await rest;
        if (extras && S.alive) {
          const first = props.items.length;
          props.setAll(extras, loader.textures);
          for (let i=first; i<props.items.length; i++) jobs.push([props.items[i].body, portal, scene]);
          wake(); drain();
        }
      }
      const models = await load;
      if (models && S.alive) {
        shrooms.setAll(models);
        shrooms.update(0, 0);
        for (const mesh of shrooms.group.children) jobs.push([mesh, portal, scene]);
        wake(); drain();
      }
    };
    const startLanding = async () => {
      const models = await loader.load('lamp');
      if (models && S.alive) {
        lamp.set(models, loader.textures.get('lamp_cap'));
        lamp.group.traverse(mesh => { if (mesh.isMesh || mesh.isSprite) jobs.push([mesh, null, scene]); });
        wake(); drain();
      }
      await Promise.all([rest,diveTask]);
      loader.status.done = true;
    };
    function stream() {
      if (P.p > 0 && !diveTask) diveTask = startDive();
      if (P.p > 0.25 && !landingTask) landingTask = startLanding();
    }
    resize(true); S.last = 0; frame(performance.now());
    await new Promise(resolve => requestAnimationFrame(resolve));
    const rest = heroTask();
    if (prism) {
      jobs.push([bg.tubeMesh, portal, scene], [portals.mesh, portal, scene], ...prism.stages, [bg.spaceMesh, null, scene]);
      drain();
    }
    stream();
    return { dispose, backend, renderer, scene, camera, state: S, status: loader.status, rest, stream, wake };
  }

  const api = {
    setProgress(p) { P.p = sat(+p || 0); E.stream(); E.wake(); },
    releasePointer() { P.tracking = false; P.pointer.set(0, 0); },
    setPointer(x, y) { P.tracking = true; P.pointer.set(Math.max(-1, Math.min(1, +x || 0)), Math.max(-1, Math.min(1, +y || 0))); },
    setHeroBox(box) { P.box = box || null; P.boxDirty = true; E.wake(); },
    setInstallHover(on) { P.hover = !reducedMotion && !!on; },
    dripFall() { if (reducedMotion) return; P.drips = Math.min(2, P.drips + 1); },
    onStats(cb) { P.statsCb = typeof cb === 'function' ? cb : null; },
    onLost(cb) { P.lostCb = typeof cb === 'function' ? cb : null; },
    dispose() { P.disposed = true; E.dispose(); },
    // not part of the contract; for the checks: what is loaded, the tier, the timeline
    _debug: { get engine() { return E; }, TIMELINE, tier: tierName, adapter: E.renderer.backend.device?.adapterInfo || null },
  };
  return api;
}
