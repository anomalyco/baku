// A moving screen print. Adjacent inks pass through paper or gold, never RGB blue.
import { T, U, PAL } from './tsl.js';
const { vec2, float, mix, sin, cos, atan, abs, length, max, smoothstep, fract, fwidth } = T;
const TAU = 6.2831853;

export function cycle(phase) {
  const wave = cos(phase);
  const pink = mix(PAL.CREAM, PAL.MAG_A, smoothstep(0.15, 0.59, wave));
  const aqua = mix(PAL.CYAN_A, PAL.CREAM, smoothstep(-0.85, -0.22, wave));
  const paper = mix(aqua, pink, smoothstep(-0.22, 0.10, wave));
  return mix(PAL.IRIS, paper, smoothstep(0.09, 0.31, abs(wave)));
}

// Wavy annuli in polar space. The same sixfold flower is printed on the paper,
// opens into the pupil, and leaves a negative afterimage in the landing sky.
export function bloom(point, time, zoom) {
  const r = length(point).add(0.0001);
  const a = atan(point.y, point.x);
  const beat = sin(time.mul(0.83));
  const turn = a.add(sin(r.mul(3.6).sub(time.mul(0.33))).mul(0.22))
    .add(sin(time.mul(0.27)).mul(0.21));
  const petal = cos(turn.mul(6).add(sin(r.mul(6).add(time.mul(0.34))).mul(0.75)));
  const bud = cos(turn.mul(12).sub(r.mul(4)).add(beat.mul(0.65)));
  const fold = petal.mul(0.114).add(bud.mul(0.046)).add(beat.mul(0.044));
  const radial = r.mul(fold.add(1)).mul(zoom);
  const phase = radial.mul(4.05).add(petal.mul(0.18)).sub(time.mul(0.095));
  const aa = fwidth(phase).mul(0.67).clamp(0.001, 0.09);
  const pigment = cycle(petal.mul(1.38).add(radial.mul(4.2)).sub(time.mul(0.27)));
  const stripe = (x, width) => {
    const d = abs(fract(phase.add(x)).sub(0.5));
    return float(1).sub(smoothstep(aa.negate().add(width), aa.add(width), d));
  };
  // Slightly misregistered plates, a gold hairline and a wide, variable-width wash.
  const wash = stripe(0, bud.mul(0.049).add(0.11));
  const key = stripe(0.25, 0.014);
  const gold = stripe(-0.29, 0.028);
  const cyan = stripe(0.195, 0.018);
  const magenta = stripe(0.305, 0.018);
  return { r, a, phase, petal, bud, pigment, wash, key, gold, cyan, magenta };
}

export function flowerPaper(p, grain, u, base) {
  const t = U.time.mul(0.68);
  const center = vec2(0, u.center.x);
  const flow = grain.sub(0.5).mul(0.078);
  const q = p.sub(center).add(flow).add(U.pointer.mul(0.014));
  const f = bloom(q.div(u.center.y), t, float(1).sub(u.dive.mul(0.22)));
  const c = mix(base, f.pigment, f.wash.mul(0.84)).toVar();
  c.assign(mix(c, PAL.CYAN_A, f.cyan.mul(0.87)));
  c.assign(mix(c, PAL.MAG_A, f.magenta.mul(0.87)));
  c.assign(mix(c, PAL.IRIS, f.gold));
  c.assign(mix(c, PAL.INK, f.key.mul(0.74)));
  // A quiet centre acts as the cutout for the hero; a second soft knockout
  // follows the actual type stack, even on a tall phone.
  const half = U.aspect.mul(0.5);
  const side = abs(p.x).div(half);
  const margins = smoothstep(0.50, 0.94, side);
  const underType = smoothstep(u.textY.add(0.09), u.textY.add(0.23), p.y);
  const clear = max(underType, margins.mul(u.margin));
  const rim = smoothstep(0.46, 0.68, f.r);
  const vignette = smoothstep(0.12, 0.34, length(vec2(half.add(p.x), float(0.5).sub(p.y))));
  const sign = smoothstep(0.11, 0.30, length(vec2(half.sub(p.x), p.y.add(0.5))));
  const lower = smoothstep(-0.45, -0.32, p.y);
  const contrast = mix(0.035, 0.90, clear).mul(vignette).mul(sign).mul(mix(0.74, 1, lower));
  const reveal = mix(contrast, 1, smoothstep(0.24, 1, u.dive));
  return mix(base, c, rim.mul(reveal));
}

export function afterimage(c, p, pulse) {
  const t = U.time;
  const q = vec2(p.x.div(U.aspect.mul(0.46).add(0.17)), p.y.sub(0.04).mul(1.68));
  const f = bloom(q, t.mul(0.47), float(0.89));
  const glow = smoothstep(0.36, 1.04, f.r).mul(float(1).sub(smoothstep(1.28, 1.84, f.r)));
  const intensity = glow.mul(pulse).mul(smoothstep(-0.43,-0.14,p.y));
  const line = f.cyan.mul(0.32).add(f.magenta.mul(0.30)).add(f.key.mul(0.68))
    .add(f.gold.mul(0.13)).add(f.wash.mul(0.07));
  const haze = sin(f.phase.mul(TAU)).mul(0.5).add(0.5);
  return mix(c, f.pigment, intensity.mul(line.add(haze.mul(0.075))));
}
