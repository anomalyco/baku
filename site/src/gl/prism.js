// Inside the iris the screen behaves like a six-mirror optical printer. The
// previous exposure lives at 1/3 resolution; type and the signature stay in HTML.
import { THREE, T, U, PAL, register } from './tsl.js';
import { diveInk } from './process.js';
import { fullScreen } from './background.js';
const { Fn, abs, sin, cos, atan, vec2, vec3, vec4, float, mix, dot, texture, length, smoothstep, screenUV, uniform } = T;

export function makePrism(source) {
  const buffer = () => new THREE.RenderTarget(1, 1, {
    depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter
  });
  const history = [buffer(), buffer()];
  const echo = texture(history[0].texture), latest = texture(history[1].texture);
  const retention = uniform(0), flow = uniform(0), velocity = U.motion, strength = uniform(0);
  const luma = c => dot(c, vec3(0.22, 0.68, 0.10));
  const image = uv => texture(source.texture, uv).rgb;
  const aspect = vec2(U.aspect, 1);

  // A slow outward curl and a decaying exposure. Keep a second, unwarped
  // luminance history for damping contrasts during a fast scroll.
  const expose = fullScreen(Fn(() => {
    const p = screenUV.sub(0.5).mul(aspect);
    const radius = length(p);
    const curl = sin(radius.mul(9).sub(U.time.mul(0.67))).mul(0.013).mul(flow);
    const trail = p.mul(float(1).sub(flow.mul(0.021))).add(vec2(p.y.negate(), p.x).mul(curl));
    const old = echo.sample(trail.div(aspect).add(0.5));
    const current = image(screenUV);
    // Only the residual exposure picks up dye. Re-injecting colour into
    // every pixel would lift the black point on each trip round the loop.
    const dye = diveInk(radius.mul(11).add(U.time.mul(0.55)).add(p.y.mul(4)));
    const delta = luma(old.rgb).sub(luma(current)).max(0);
    const color = mix(current, old.rgb, retention)
      .add(dye.mul(delta).mul(float(1).sub(retention)).mul(0.72));
    const lum = mix(luma(current), echo.sample(screenUV).a, retention);
    return vec4(color, lum);
  })());
  const print = fullScreen(Fn(() => {
    const p = screenUV.sub(0.5).mul(aspect);
    const r = length(p), theta = atan(p.y, p.x);
    const k = cos(theta.mul(6).add(sin(r.mul(5).sub(U.time.mul(0.36)))));
    const radial = r.mul(8).sub(U.time.mul(0.7));
    const ripple = sin(radial.add(k.mul(1.7))).mul(0.033);
    const wave = p.mul(ripple).add(vec2(p.y.negate(), p.x).mul(sin(radial).mul(0.04)));
    const q = p.add(wave.mul(strength));
    const uv = q.div(aspect).add(0.5);
    const scene = image(uv);
    const folded = T.acos(k.clamp(-1,1)).div(6).add(U.time.mul(0.076));
    const reflected = vec2(cos(folded), sin(folded)).mul(r).mul(0.88).div(aspect).add(0.5);
    const ghosts = latest.sample(reflected);
    const last = latest.sample(uv);
    const aura = smoothstep(0.1, 0.46, r).mul(smoothstep(0.18, 0.72, luma(ghosts.rgb)));
    const body = mix(scene, last.rgb, velocity.mul(0.34).add(0.09));

    // Print the two displaced edges in cyan and magenta rather than splitting
    // RGB channels, which would introduce a blue fringe outside the palette.
    const prism = p.div(aspect).mul(sin(radial).mul(0.005).add(0.016));
    const mid = luma(scene);
    const left = smoothstep(0.04, 0.49, luma(image(uv.sub(prism))).sub(mid));
    const right = smoothstep(0.04, 0.49, luma(image(uv.add(prism))).sub(mid));
    const foil = diveInk(k.mul(1.82).add(radial.mul(0.65)).add(U.time.mul(0.84)));
    const trail = smoothstep(0.07, 0.62, luma(last.rgb).sub(mid));
    const ghost = mix(body, foil, aura.mul(0.55).add(trail.mul(0.37)).mul(float(1).sub(mid)));
    const edge = mix(mix(ghost, PAL.CYAN_B, left.mul(0.85)), PAL.MAG_B, right.mul(0.85));
    // Compress luminance in flight without the old grey veil.
    const exposure = edge.mul(last.a.add(0.24).div(luma(edge).add(0.24)).clamp(0.45, 1.4));
    const damped = mix(edge, exposure, velocity.mul(0.65));
    return vec4(register(mix(scene, damped, strength)), 1);
  })());

  let read = 0, valid = false, elapsed = 0;
  return {
    stages: [[expose, history[1]], [print, null]],
    draw(renderer, camera, dt, amount) {
      const w = Math.ceil(source.width / 3), h = Math.ceil(source.height / 3);
      if (history[0].width !== w || history[0].height !== h) {
        for (const target of history) target.setSize(w, h);
        valid = false;
      }
      // Only the final optical composite runs at display resolution.
      // Integrate exposure at 30 Hz independently of the refresh rate.
      strength.value = amount;
      elapsed += dt;
      if (!valid || elapsed >= 1/30 - 0.0005) {
        const write = 1 - read;
        flow.value = Math.min(2, elapsed * 60);
        retention.value = valid ? Math.exp(-elapsed / 0.13) : 0;
        echo.value = history[read].texture;
        latest.value = history[write].texture;
        renderer.setRenderTarget(history[write]);
        renderer.render(expose, camera);
        read = write; valid = true; elapsed = 0;
      }
      renderer.setRenderTarget(null);
      renderer.render(print, camera);
    },
    reset() { valid = false; elapsed = 0; },
    dispose() {
      for (const target of history) target.dispose();
      for (const mesh of [expose, print]) { mesh.material.dispose(); mesh.geometry.dispose(); }
    }
  };
}
