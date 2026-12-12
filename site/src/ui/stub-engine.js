// src/ui/stub-engine.js: NOT the site's engine (that is src/gl/main.js). A stand-in with the same contract, for building and testing the
// page before the engine exists and without a GPU (address: ?engine=stub; &stub=slow: it reports 10 frames a second at its lowest tier;
// &stub=lost: it loses its device after a second). It draws the three grounds flat (cream, rings, deep space) and a box where the page says the
// mushroom belongs, and writes down what the page tells it in window.__stub.
export async function init(canvas, opts) {
  const g = canvas.getContext('2d'), mode = new URLSearchParams(location.search).get('stub');
  const log = (window.__stub = { quality: opts && opts.quality, reducedMotion: !!(opts && opts.reducedMotion), box: opts && opts.heroBox, progress: 0, pointer: [0, 0], hover: false, drips: 0, frames: 0, boxes: 0 });
  let raf = 0, stats = null, lost = null, t0 = performance.now(), n = 0;
  const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t)), rgb = (c) => 'rgb(' + c.join(',') + ')', sat = (x) => Math.min(1, Math.max(0, x));
  const CREAM = [243, 234, 216], INK = [29, 22, 20], SPACE = [18, 12, 22], CYAN = [28, 200, 189], MAG = [217, 48, 159];
  const draw = (now) => {
    raf = requestAnimationFrame(draw); log.frames++; n++;
    if (now - t0 >= 1000) { if (stats) stats(mode === 'slow' ? { fps: 10, lowest: true } : { fps: n * 1000 / (now - t0), lowest: false }); t0 = now; n = 0; }
    const w = canvas.clientWidth, h = canvas.clientHeight; if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const s = log.progress * 3, dive = sat((s - 1) / 0.25) * (1 - sat((s - 2.0) / 0.25)), land = sat((s - 2.0) / 0.25), b = log.box || { cx: w / 2, cy: 0.42 * h, size: 0.34 * h };
    g.fillStyle = rgb(mix(CREAM, SPACE, land)); g.fillRect(0, 0, w, h);
    if (dive > 0) { g.globalAlpha = dive; for (let i = 14; i > 0; i--) { g.beginPath(); g.arc(w / 2, h / 2, i * Math.max(w, h) / 16, 0, 7); g.fillStyle = rgb([CYAN, CREAM, MAG, CREAM][i % 4]); g.fill(); } g.globalAlpha = 1; }
    const k = s < 1 ? 1 : land ? 0.3 : 1 + (s - 1) * 6, sz = b.size * 0.9 * k, cy = land ? Math.min(b.cy, 0.16 * h) : b.cy;
    if (dive < 1) { g.globalAlpha = 1 - dive; g.fillStyle = rgb(INK); g.fillRect(b.cx - sz / 2, cy - sz / 2, sz, sz); g.fillStyle = rgb([255, 219, 38]); g.beginPath(); g.ellipse(b.cx + log.pointer[0] * sz * 0.06, cy - sz * 0.22 - log.pointer[1] * sz * 0.035, sz * (log.hover ? 0.2 : 0.15), sz * (log.hover ? 0.115 : 0.087), 0, 0, 7); g.fill(); g.globalAlpha = 1; }
  };
  raf = requestAnimationFrame(draw);
  if (mode === 'lost') setTimeout(() => { if (lost) lost('the stand-in lost its device'); }, 1000);
  return {
    setProgress(p) { log.progress = p; }, setPointer(x, y) { log.pointer = [x, y]; }, setInstallHover(on) { log.hover = !!on; }, dripFall() { log.drips++; }, setHeroBox(b) { log.box = b; log.boxes++; }, setHeroRect(r) { log.rect = r; }, releasePointer() { log.released = (log.released || 0) + 1; },
    onStats(cb) { stats = cb; }, onLost(cb) { lost = cb; }, dispose() { cancelAnimationFrame(raf); log.disposed = true; },
  };
}