#!/usr/bin/env node
// serve.mjs [port] [--gzip] [--root DIR]: a static server on the site folder (or DIR, e.g. dist), on 127.0.0.1 so the browser treats it as a
// secure context and WebGPU is available. No compression (unless --gzip), Cache-Control: no-cache, .js as JavaScript, unknown types (also .wasm,
// .glb, .ktx2) as application/octet-stream, byte ranges.
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import zlib from 'node:zlib'; import { fileURLToPath } from 'node:url';
export const SITE = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const MIME = { html: 'text/html; charset=utf-8', js: 'text/javascript', css: 'text/css', json: 'application/json', svg: 'image/svg+xml', png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg',
  webp: 'image/webp', avif: 'image/avif', woff2: 'font/woff2', ico: 'image/x-icon', txt: 'text/plain; charset=utf-8', md: 'text/markdown; charset=utf-8' };
const TEXT = /^(text\/|application\/json|image\/svg)/;
export function serve(port = 0, { gzip = false, root = SITE, host = '127.0.0.1' } = {}) {
  const srv = http.createServer((req, res) => {
    let p; try { p = decodeURIComponent(new URL(req.url, 'http://x').pathname); } catch (e) { res.writeHead(400).end(); return; }
    let f = path.join(root, p); if (f !== root && !f.startsWith(root + path.sep)) { res.writeHead(403).end(); return; }
    if (fs.existsSync(f) && fs.statSync(f).isDirectory()) f = path.join(f, 'index.html');
    if (!fs.existsSync(f)) { res.writeHead(404, { 'Content-Type': 'text/plain' }).end('not found'); return; }
    const type = MIME[path.extname(f).slice(1).toLowerCase()] || 'application/octet-stream', size = fs.statSync(f).size, h = { 'Content-Type': type, 'Cache-Control': 'no-cache', 'Accept-Ranges': 'bytes' };
    const m = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range || '');
    if (m) { const a = m[1] ? +m[1] : size - +m[2], b = m[1] && m[2] ? Math.min(+m[2], size - 1) : size - 1;
      res.writeHead(206, { ...h, 'Content-Range': `bytes ${a}-${b}/${size}`, 'Content-Length': b - a + 1 }); fs.createReadStream(f, { start: a, end: b }).pipe(res); return; }
    if (gzip && (TEXT.test(type) || /\.wasm$/.test(f)) && /gzip/.test(req.headers['accept-encoding'] || '')) { const z = zlib.gzipSync(fs.readFileSync(f), { level: 9 });
      res.writeHead(200, { ...h, 'Content-Encoding': 'gzip', 'Content-Length': z.length }).end(z); return; }
    res.writeHead(200, { ...h, 'Content-Length': size }); fs.createReadStream(f).pipe(res);
  });
  return new Promise((ok) => srv.listen(port, host, () => ok({ srv, port: srv.address().port, url: `http://127.0.0.1:${srv.address().port}/` })));
}
if (process.argv[1] === fileURLToPath(import.meta.url)) { const a = process.argv.slice(2), r = a.indexOf('--root'), root = r < 0 ? SITE : path.resolve(a[r + 1]);
  const s = await serve(+(a.find((x) => /^\d+$/.test(x)) || 8093), { gzip: a.includes('--gzip'), root }); console.log('serving ' + root + ' at ' + s.url + (a.includes('--gzip') ? ' (gzip on)' : '')); }