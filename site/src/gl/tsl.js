// src/gl/tsl.js - what every part of the engine shares: three for WebGPU and its shading language TSL, the brand palette, the
// shared uniforms, the small noise texture, and the last steps every surface takes (light, fog, the description's dimming, the dive's ink).
//
// COLOUR: the renderer writes straight to the canvas (no tone mapping, output colour space = working colour space, so three adds no extra
// full-screen pass and no intermediate target). Every material here therefore outputs sRGB DISPLAY values itself: the palette's hex values
// are what is on screen.
import * as THREE from '../../vendor/three.webgpu.min.js';
export { THREE };
export const T = THREE.TSL;
const { uniform, vec2, vec3, float, screenCoordinate, screenSize, mix, exp, max, min, length, abs, dot, normalize, smoothstep, cameraPosition, positionWorld, normalWorld, reflect, pow } = T;

export const hex3 = (h) => vec3(((h >> 16) & 255) / 255, ((h >> 8) & 255) / 255, (h & 255) / 255);
export const PAL = { CYAN_A: hex3(0x1cc8bd), CYAN_B: hex3(0x63e6d0), MAG_A: hex3(0xd9309f), MAG_B: hex3(0xf562b9), IRIS: hex3(0xffdb26), CREAM: hex3(0xf3ead8), INK: hex3(0x1d1614), SPACE: hex3(0x120c16),
  VIOLET: vec3(0.42, 0.17, 0.56) };                             // hue 278: clear of the forbidden 190-255 band

// One set of uniforms for the whole engine; main.js writes them once a frame.
export const U = {
  time: uniform(0), ink: uniform(0), dim: uniform(0),            // seconds; the dive's ink 0..1; the dimming behind the description 0..1
  fog: uniform(0), far: uniform(new THREE.Vector3(0.114, 0.086, 0.078)),          // the tube's distance fog 0..1 and what it fades to
  keyDir: uniform(new THREE.Vector3(-0.35, 0.8, 0.5).normalize()), amb: uniform(0.62), key: uniform(0.38),        // one cheap light for the things that are lit
  lampPos: uniform(new THREE.Vector3()), lamp: uniform(0),       // the landing's lamp: where, how strong
  haze: uniform(0),                                              // the hero's props sit far back in the paper's light: how much of it lies over them
  pointer: uniform(new THREE.Vector2()), aspect: uniform(1),
  camR: uniform(new THREE.Vector3(1, 0, 0)), camU: uniform(new THREE.Vector3(0, 1, 0)), camF: uniform(new THREE.Vector3(0, 0, -1)), tan: uniform(new THREE.Vector2(1, 1)),      // the lens' axes and half-angles (the tube's rays)
};

// screen position round the middle of the picture, in picture heights, y up
export const centred = () => { const s = screenCoordinate.xy.sub(screenSize.mul(0.5)).div(screenSize.y); return vec2(s.x, s.y.negate()); };

// the last steps of every surface: the dimming to 60 % behind the description's card, then the ink that swallows the picture in the dive
export const finish = (c) => { const p = centred(); const q = abs(p).sub(vec2(0.34, 0.15)); const box = length(max(q, 0.0)).add(min(max(q.x, q.y), 0.0));
  const dimmed = c.mul(float(1).sub(U.dim.mul(0.4).mul(float(1).sub(smoothstep(0.0, 0.24, box)))));
  return mix(dimmed, PAL.INK, U.ink); };
// the tube's distance fog (the same on its wall, its portals and everything that flies in it)
export const fogged = (c) => { const t = length(positionWorld.sub(cameraPosition)); const f = float(1).sub(exp(max(t.sub(1.5), 0.0).mul(-0.062))); return mix(c, U.far, f.mul(U.fog)); };
// one cheap light: ambient + a wrapped key, and in the landing the lamp's warm light falling off with distance
export const lit = (c, n) => { const k = dot(n, U.keyDir).mul(0.5).add(0.5); const toLamp = U.lampPos.sub(positionWorld); const d2 = dot(toLamp, toLamp);
  const lamp = max(dot(n, normalize(toLamp)), 0.0).mul(U.lamp).div(d2.mul(0.004).add(1.0));
  return c.mul(U.amb.add(U.key.mul(k))).add(c.mul(vec3(1.25, 0.92, 0.62)).mul(lamp)); };
// polished metal without an environment map: what a mirror ball would show of a cream sky over ink ground, by the reflected ray's height
export const chrome = (tint, n) => { const v = normalize(cameraPosition.sub(positionWorld)); const r = reflect(v.negate(), n);
  const sky = smoothstep(-0.25, 0.35, r.y); const band = smoothstep(0.02, 0.0, abs(r.y.sub(0.05)));
  return mix(PAL.INK.mul(1.6), PAL.CREAM, sky).mul(tint).add(band.mul(0.25)).add(pow(max(dot(r, U.keyDir), 0.0), 24.0).mul(0.6)); };
export const worldNormal = () => normalize(normalWorld);

// A small tiling noise texture (256 x 256, four independent smooth fields in its four channels), made once on the CPU: the paper's marbling
// and the nebula read it a few times instead of computing noise for every pixel.
export function makeNoiseTexture(size = 256) {
  const data = new Uint8Array(size * size * 4); const lat = (seed, n) => { const g = new Float32Array(n * n); let s = seed; for (let i = 0; i < n * n; i++) { s = (s * 16807) % 2147483647; g[i] = s / 2147483647; } return g; };
  for (let ch = 0; ch < 4; ch++) { const L = [[4, 0.55], [8, 0.28], [16, 0.17]].map(([n, a], o) => ({ n, a, g: lat(1234 + ch * 977 + o * 131, n) }));
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) { let v = 0;
      for (const { n, a, g } of L) { const fx = x / size * n, fy = y / size * n; const x0 = Math.floor(fx), y0 = Math.floor(fy); let tx = fx - x0, ty = fy - y0; tx = tx * tx * tx * (tx * (tx * 6 - 15) + 10); ty = ty * ty * ty * (ty * (ty * 6 - 15) + 10);
        const x1 = (x0 + 1) % n, y1 = (y0 + 1) % n; v += a * ((g[y0 * n + x0] * (1 - tx) + g[y0 * n + x1] * tx) * (1 - ty) + (g[y1 * n + x0] * (1 - tx) + g[y1 * n + x1] * tx) * ty); }
      data[(y * size + x) * 4 + ch] = Math.max(0, Math.min(255, Math.round(v * 255))); } }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType); tex.wrapS = tex.wrapT = THREE.RepeatWrapping; tex.magFilter = THREE.LinearFilter; tex.minFilter = THREE.LinearFilter; tex.generateMipmaps = false;
  tex.colorSpace = THREE.NoColorSpace; tex.needsUpdate = true; return tex;
}
