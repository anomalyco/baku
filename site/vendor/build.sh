#!/bin/bash
# vendor/build.sh: rebuilds vendor/ from npm. three.webgpu.min.js is three r187 for WebGPU with TSL, for the source tree; the built site bundles
# tools/site-three.js instead. meshopt.js is the meshoptimizer decoder. Needs bun and the network.
set -e
cd "$(dirname "$0")"; V=${1:-0.187.0}; M=${2:-1.3.0}; rm -rf _tmp; mkdir -p _tmp; cd _tmp
curl -fs --max-time 180 -o three.tgz https://registry.npmjs.org/three/-/three-$V.tgz; tar xzf three.tgz
cp ../_src/webgpu-entry.js .
bun build webgpu-entry.js --outfile ../three.webgpu.min.js --minify --format esm --target browser
cp package/LICENSE ../LICENSE-three.txt
rm -rf package; curl -fs --max-time 180 -o meshopt.tgz https://registry.npmjs.org/meshoptimizer/-/meshoptimizer-$M.tgz; tar xzf meshopt.tgz
cp package/meshopt_decoder.mjs ../meshopt.js; cp package/LICENSE.md ../LICENSE-meshopt.txt
cd ..; rm -rf _tmp; ls -la three.webgpu.min.js meshopt.js