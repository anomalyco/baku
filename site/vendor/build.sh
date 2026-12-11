#!/bin/bash
# vendor/build.sh: rebuilds vendor/ from the npm tarball of three. Needs bun and the network.
set -e
cd "$(dirname "$0")"; V=${1:-0.187.0}; rm -rf _tmp; mkdir -p _tmp basis; cd _tmp
curl -s --max-time 180 -o three.tgz https://registry.npmjs.org/three/-/three-$V.tgz; tar xzf three.tgz
cp ../_src/loaders-entry.js ../_src/webgpu-entry.js .
bun build webgpu-entry.js --outfile ../three.webgpu.min.js --minify --format esm --target browser
bun build loaders-entry.js --outfile ../three-loaders.min.js --minify --format esm --target browser --external three
sed -i 's#from"three"#from"./three.webgpu.min.js"#g; s#from "three"#from "./three.webgpu.min.js"#g' ../three-loaders.min.js
cp package/examples/jsm/libs/basis/basis_transcoder.js package/examples/jsm/libs/basis/basis_transcoder.wasm package/examples/jsm/libs/basis/README.md ../basis/
cp package/LICENSE ../LICENSE-three.txt
cd ..; rm -rf _tmp; rm -f three.min.js
if grep -q 'from"three"\|from "three"' three-loaders.min.js; then echo "a bare import of three is left in three-loaders.min.js"; exit 1; fi
ls -la three.webgpu.min.js three-loaders.min.js basis/