// src/ui/app.js: the page's behaviour. With JavaScript the page ALWAYS runs over the engine (src/gl/main.js):
// WebGPU where it exists, otherwise the same engine on WebGL2; reduced motion too (the engine is told: `reducedMotion`). There is no video and no
// second layout: if the engine cannot start (or gives up), the page is what the HTML is by itself: the still of the hero and the text.
// The canvas and the engine (init, setProgress, ... as in src/ui/stub-engine.js); the scroll, eased, drives the engine (no scroll-jacking: the browser
// scrolls, we only read it); the install pill.
// Dev switches in the address: ?still (the still page on any machine); ?engine=stub (src/ui/stub-engine.js instead of src/gl/main.js, no GPU
// needed; not on the built site), with &stub=slow (it reports 10 frames a second at its lowest tier) or &stub=lost (it loses its device).
import { CONTENT } from '../content.js';

const d = document, root = d.documentElement, cls = root.classList, Q = new URLSearchParams(location.search);
const $ = (s, el = d) => el.querySelector(s), $$ = (s, el = d) => [...el.querySelectorAll(s)];
const get = (path) => path.split('.').reduce((o, k) => (o == null ? o : o[k]), CONTENT);
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const calm = !!(window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches);
CONTENT.title = CONTENT.name + ': ' + CONTENT.tagline;

// ---------------------------------------------------------------- the strings (the HTML already holds them: this only keeps it true to content.js)
function hydrate() {
  for (const el of $$('[data-c]')) { const v = get(el.dataset.c); if (typeof v === 'string' && el.textContent !== v) el.textContent = v; }
  for (const el of $$('[data-href]')) { const v = get(el.dataset.href); if (typeof v === 'string' && el.getAttribute('href') !== v) el.setAttribute('href', v); }
  for (const el of $$('[data-c-attr]')) { const [attr, path] = el.dataset.cAttr.split(':'), v = get(path); if (typeof v === 'string' && el.getAttribute(attr) !== v) el.setAttribute(attr, v); }
  for (const el of $$('[data-cmd]')) {                     // the install line: every word its own unbreakable piece (it may wrap between words, never inside the address)
    if (el.textContent === CONTENT.install) continue;
    el.textContent = ''; CONTENT.install.split(' ').forEach((word, i) => { if (i) el.append(' '); const s = d.createElement('span'); s.textContent = word; el.append(s); });
  }
}

// ---------------------------------------------------------------- the install pill: copy -> "copied" for 1.5 s, said aloud once; one drip falls
let engine = null;
async function copyText(text) {
  try { await navigator.clipboard.writeText(text); return true; } catch (e) { /* no clipboard API (an insecure origin, an old browser): the old way */ }
  const ta = d.createElement('textarea'); ta.value = text; ta.setAttribute('readonly', ''); ta.style.cssText = 'position:fixed;top:0;left:0;width:1px;height:1px;opacity:0';
  d.body.append(ta); ta.select(); let ok = false; try { ok = d.execCommand('copy'); } catch (e) { /* refused */ } ta.remove(); return ok;
}
function pills() {
  const live = $('#live');
  for (const box of $$('[data-install]')) {
    const btn = $('.copy', box), cmd = $('.cmd', box); let timer = 0;
    btn.addEventListener('click', async () => {
      const ok = await copyText(CONTENT.install);
      if (!ok) { const r = d.createRange(); r.selectNodeContents(cmd); const s = getSelection(); s.removeAllRanges(); s.addRange(r); return; }      // could not copy: the line is selected instead
      btn.dataset.state = 'done'; live.textContent = ''; requestAnimationFrame(() => { live.textContent = CONTENT.copy.announce; });
      if (engine) try { engine.dripFall(); } catch (e) { /* the engine's business */ }
      clearTimeout(timer); timer = setTimeout(() => { delete btn.dataset.state; live.textContent = ''; }, 1500);
    });
    const hover = (on) => { if (engine) try { engine.setInstallHover(on); } catch (e) { /* */ } };      // (a finger has no hover: the pill is "hovered" while it is touched or has the focus)
    box.addEventListener('pointerenter', () => hover(true)); box.addEventListener('pointerleave', () => hover(false));
    box.addEventListener('focusin', () => hover(true)); box.addEventListener('focusout', () => hover(false));
    // Where the line is wider than its pill (the phone's column) it scrolls sideways: it is a keyboard stop there, its right end fades while
    // there is more to the right, and it runs to its end when it takes the focus.
    const fit = () => { const over = cmd.scrollWidth > cmd.clientWidth + 1; if (over) cmd.tabIndex = 0; else cmd.removeAttribute('tabindex'); cmd.classList.toggle('fade', over && cmd.scrollWidth - cmd.clientWidth - cmd.scrollLeft > 2); };
    fit(); cmd.addEventListener('scroll', fit, { passive: true }); if ('ResizeObserver' in window) new ResizeObserver(fit).observe(cmd);
    cmd.addEventListener('focus', () => { if (cmd.scrollWidth > cmd.clientWidth + 1) cmd.scrollTo({ left: cmd.scrollWidth, behavior: calm ? 'auto' : 'smooth' }); });
  }
}

// ---------------------------------------------------------------- no engine: the page is the HTML by itself again (the still of the hero and the text)
let gone = false, raf = 0; const stop = () => { cancelAnimationFrame(raf); raf = 0; };
function toStill(why) {
  if (gone) return; gone = true; stop();
  if (engine) { try { engine.dispose(); } catch (e) { /* */ } engine = null; }
  $('.hero').removeAttribute('style');
  $('.hero').after($('#signature'));
  $('#signature').removeAttribute('style');
  const c = $('#gl'); if (c) c.remove(); $('#cube').style.visibility = '';
  cls.remove('gl', 'gl-on', 'deep'); cls.add('fb'); root.style.removeProperty('--card-o'); root.dataset.fallback = why;      // (`fb` + data-fallback: what the checks read)
}

// ---------------------------------------------------------------- the page over the engine
// The hero stays pinned until its ink fades. All coordinates are local to the sticky section.
function cubeBox() {
  const r = $('.frame').getBoundingClientRect(), tag = $('.tagline').getBoundingClientRect();
  const top = $('.hero').getBoundingClientRect().top;
  return { cx: r.left + r.width / 2, cy: r.top + r.height / 2 - top, size: r.height,
    tagline: tag.top + tag.height / 2 - top, width: innerWidth };
}

// The signature dives into the pupil and reappears from the same vanishing point in space.
// Opposite print-colour shadows pull apart in transit and register again on landing.
function signaturePath() {
  const el = $('#signature'), hero = $('.hero');
  const footer = $('.landing footer');
  let dx, dy;
  const measure = () => {
    dx = innerWidth / 2 - el.offsetLeft - el.offsetWidth / 2;
    dy = innerHeight / 2 - el.offsetTop - el.offsetHeight / 2;
  };
  measure();
  return { measure, update(p) {
    const opacity = 1 - smooth(0.018, 0.128, p);
    hero.style.opacity = opacity;
    hero.style.pointerEvents = opacity ? '' : 'none';
    const landing = p > 0.5;
    // A narrow landing has no side margin. Let the same signature scroll in
    // below the legal line and link, never across a download button.
    const docked = landing && innerWidth < 768;
    if (docked !== (el.parentElement === footer)) {
      if (docked) { el.removeAttribute('style'); footer.append(el); }
      else { hero.after(el); measure(); }
    }
    if (docked) {
      el.style.opacity = smooth(0.91, 0.985, p);
      return;
    }
    const flight = landing ? 1 - smooth(0.695, 0.94, p) : smooth(0.035, 0.291, p);
    const arc = Math.sin(Math.PI * flight);
    el.style.opacity = 1 - smooth(0.92, 1, flight);
    el.style.visibility = flight === 1 ? 'hidden' : '';
    el.style.color = landing || p > 0.23 ? 'var(--cream)' : 'var(--ink)';
    if (calm) return;
    const side = innerWidth < 768 ? 0.27 : 0.065;
    const x = dx * flight + innerWidth * side * arc * (landing ? -1 : 1);
    const y = dy * flight - innerHeight * 0.12 * arc;
    el.style.transform = flight ? `translate3d(${x}px,${y}px,0) rotate(${arc * (landing ? -17 : 22)}deg) scale(${1 - flight * 0.78 + arc * 0.65})` : '';
    el.style.filter = flight ? `drop-shadow(${-4 * arc}px 0 var(--cyan)) drop-shadow(${4 * arc}px 0 var(--magenta))` : '';
  }};
}

async function startGL() {
  const stub = Q.get('engine') === 'stub' && import.meta.url.includes('/src/');
  const canvas = d.createElement('canvas'); canvas.id = 'gl'; canvas.setAttribute('aria-hidden', 'true'); d.body.prepend(canvas);
  let box = cubeBox();
  try {
    const url = new URL(stub ? './stub-engine.js' : '../gl/main.js', import.meta.url);
    const mod = await import(url.href);
    engine = await Promise.race([mod.init(canvas, { quality: 'auto', cubeBox: box, reducedMotion: calm, forceWebGL: Q.has('fallback') || Q.get('backend') === 'webgl2' }), new Promise((_, no) => setTimeout(() => no(new Error('the engine did not start in 20 s')), 20000))]);
  } catch (e) { console.warn('[baku] the engine did not start; the still page instead:', e); return toStill('no engine'); }
  if (gone) { try { engine.dispose(); } catch (e) { /* */ } engine = null; return; }
  cls.add('gl-on');
  const signature = signaturePath();
  const debug = engine._debug;
  const report = window.__baku = {
    backend: debug?.engine.backend, tier: debug?.tier, adapter: debug?.adapter?.vendor,
    reducedMotion: calm, assets: debug?.engine.status
  };
  engine.onStats?.(s => { report.stats = s; report.backend = s.backend; });
  if (engine.onLost) engine.onLost(() => toStill('device lost'));

  // the scroll: the browser's own position, eased (lerp 0.08 a frame at 60 Hz, the same pace at any refresh rate), 0..1 over the page
  const range = () => Math.max(1, root.scrollHeight - innerHeight), target = () => Math.min(1, Math.max(0, scrollY / range()));
  let p = target(), sent = -1, last = performance.now();
  const frame = (now) => {
    raf = requestAnimationFrame(frame);
    const dt = Math.min(100, now - last); last = now; const t = target();
    p = calm ? t : p + (t - p) * (1 - Math.pow(1 - 0.08, dt / (1000 / 60)));
    if (Math.abs(t - p) < 0.00004) p = t;
    if (p === sent) return; sent = p; engine.setProgress(p); signature.update(p);
    const s = p * 3;                                      // how far down, in screens: the description is there from 115 to 200
    root.style.setProperty('--card-o', (smooth(1.10, 1.20, s) * (1 - smooth(1.95, 2.05, s))).toFixed(3));
    cls.toggle('deep', p > 0.62);                         // past the tunnel the ground under the page is deep space (an overscroll at the bottom shows no paper)
  };
  $('.hero').addEventListener('focusin', () => {
    if (target() > 0.06) scrollTo({top: 0, behavior: 'instant'});
  });
  frame(last);
  d.addEventListener('visibilitychange', () => { if (d.hidden) stop(); else if (!raf && engine) { last = performance.now(); raf = requestAnimationFrame(frame); } });
  // The pointer, -1..1, x to the right, y UP: the mouse or pen as it moves; a finger while it is down and dragging (passive: scrolling is never
  // held up), and when it lifts the engine is told (releasePointer: the eye drifts back to its own gaze). Not with reduced motion.
  if (!calm) {
    const point = (x, y) => { if (engine) engine.setPointer(x / innerWidth * 2 - 1, 1 - y / innerHeight * 2); };
    addEventListener('pointermove', (e) => { if (e.pointerType !== 'touch') point(e.clientX, e.clientY); }, { passive: true });
    const touch = (e) => { const t = e.touches[0]; if (t) point(t.clientX, t.clientY); }, lift = (e) => { if (engine && engine.releasePointer && !e.touches.length) engine.releasePointer(); };
    addEventListener('touchstart', touch, { passive: true }); addEventListener('touchmove', touch, { passive: true }); addEventListener('touchend', lift, { passive: true }); addEventListener('touchcancel', lift, { passive: true });
  }
  // the layout changes (a turned phone, a resized window; NOT the address bar coming and going: the width stays): the cube's place again, once it settles
  let timer = 0;
  addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(() => {
    if (!engine) return;
    box = cubeBox(); engine.setCubeBox?.(box);
    signature.measure(); signature.update(p);
  }, 250); }, { passive: true });
}

hydrate(); pills();
// UA-CH reports the OS; Safari on iPad can expose a desktop Mac platform.
const platform = navigator.userAgentData?.platform || navigator.platform;
if (/^Mac/i.test(platform) && navigator.maxTouchPoints <= 1) {
  $('.downloads .primary').classList.remove('primary');
  $('[data-href="downloads.mac.href"]').classList.add('primary');
}
if (cls.contains('gl')) startGL();