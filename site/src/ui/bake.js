// src/ui/bake.js: writes the strings and links of src/content.js into index.html (the page must be complete WITHOUT JavaScript, and the strings
// live in one object).     bun src/ui/bake.js        (or node; `--check` only says whether index.html is up to date, exit 1 if not)
import { readFileSync, writeFileSync } from 'node:fs';
import { CONTENT } from '../content.js';
const file = new URL('../../index.html', import.meta.url), esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'), att = (s) => esc(s).replace(/"/g, '&quot;');
CONTENT.title = CONTENT.name + ': ' + CONTENT.tagline;
const get = (path) => path.split('.').reduce((o, k) => (o == null ? o : o[k]), CONTENT);
let html = readFileSync(file, 'utf8'); const before = html;
html = html.replace(/(<[a-z0-9]+\b[^>]*\bdata-c="([^"]+)"[^>]*>)([^<]*)(?=<)/g, (m, open, path, old) => { const v = get(path); return typeof v === 'string' ? open + esc(v) : m; });
html = html.replace(/<[a-z0-9]+\b[^>]*\bdata-href="([^"]+)"[^>]*>/g, (tag, path) => { const v = get(path); return typeof v === 'string' ? tag.replace(/\bhref="[^"]*"/, 'href="' + att(v) + '"') : tag; });
html = html.replace(/<[a-z0-9]+\b[^>]*\bdata-c-attr="([^":]+):([^"]+)"[^>]*>/g, (tag, attr, path) => { const v = get(path); return typeof v === 'string' ? tag.replace(new RegExp('\\b' + attr + '="[^"]*"'), attr + '="' + att(v) + '"') : tag; });
html = html.replace(/(<code\b[^>]*\bdata-cmd[^>]*>)([\s\S]*?)(<\/code>)/g, (m, open, old, close) => open + CONTENT.install.split(' ').map((w) => '<span>' + esc(w) + '</span>').join(' ') + close);
// Use the official mushroom lockup unchanged on the first paint and static page.
const lockup = readFileSync(new URL('../../brand/baku-lockup-light.svg', import.meta.url), 'utf8').trim();
html = html.replace(/(<div class="lockup" aria-hidden="true">)[\s\S]*?(<\/div>)/, (_, open, close) => open + lockup + close);
if (process.argv.includes('--check')) { console.log(html === before ? 'index.html is up to date with src/content.js' : 'index.html is NOT up to date: run bun src/ui/bake.js'); process.exit(html === before ? 0 : 1); }
if (html !== before) writeFileSync(file, html);
console.log(html === before ? 'nothing to change' : 'index.html written from src/content.js');