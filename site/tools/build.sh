#!/usr/bin/env bash
# tools/build.sh: the built site into dist/: what a visitor's browser loads and nothing else (the UI and the scene bundled and minified with
# bun, a site-only three.js bundle, the packed assets, icons, fonts and stills). Serve dist/ from any static host. Needs bun.
# SITE_ORIGIN=https://example.com makes og:image and twitter:image absolute, as link previews require.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d tools/node_modules/three ] || (cd tools && bun install --frozen-lockfile)
rm -rf dist.new && mkdir -p dist.new
bun src/ui/bake.js --check
mkdir -p dist.new/build/ui dist.new/build/gl dist.new/vendor dist.new/assets dist.new/fallback dist.new/fonts
og=; [ -z "${SITE_ORIGIN:-}" ] || og="s|content=\"og-image.png\"|content=\"${SITE_ORIGIN%/}/og-image.png\"|g"
sed "s|src/ui/|build/ui/|g;s|src/gl/|build/gl/|g;$og" index.html > dist.new/index.html
bun build src/gl/main.js --target browser --minify --external '../../vendor/*' --outfile dist.new/build/gl/main.js
bun build src/ui/app.js --target browser --minify --outfile dist.new/build/ui/app.js
cp favicon.ico favicon.svg apple-touch-icon.png og-image.png manifest.json dist.new/
cp icon-{192,512}.png icon-maskable-{192,512}.png dist.new/
cp vendor/meshopt.js vendor/LICENSE-*.txt dist.new/vendor/
bun build tools/site-three.js --target browser --minify --outfile dist.new/vendor/three.webgpu.min.js
cp -R assets/runtime dist.new/assets/
cp fallback/hero-still.webp fallback/hero-phone.webp fallback/tunnel-still.webp dist.new/fallback/
cp fonts/*.woff2 fonts/OFL-*.txt dist.new/fonts/
rm -rf dist.old; [ -d dist ] && mv dist dist.old; mv dist.new dist; rm -rf dist.old
echo "dist: $(find dist -type f | wc -l) files, $(du -sb dist | cut -f1) bytes"
[ -n "${SITE_ORIGIN:-}" ] || echo "note: og:image is relative; set SITE_ORIGIN for link previews"
# every file the page references must be there
missing=0
for f in $(grep -oE '[[:space:]](src|href)="[^"#:]+"' dist/index.html | sed -E 's/^[[:space:]](src|href)="//; s/"$//' | grep -v '^$'); do [ -e "dist/$f" ] || { echo "MISSING in dist: $f"; missing=1; }; done
exit $missing