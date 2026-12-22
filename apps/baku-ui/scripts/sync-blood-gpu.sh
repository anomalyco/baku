#!/usr/bin/env bash
# Local only. Prepare the checkout's native dependencies before running this.
set -euo pipefail
cd "$(dirname "$0")/.."
repo="${BLOOD_GPU_REPO:-$HOME/work/blood-gpu}"
if [[ ! -d "$repo/engine" && -d "$HOME/work/blood-gpu-018-clean/engine" ]]; then
  repo="$HOME/work/blood-gpu-018-clean"
fi
mkdir -p deps
stage=$(mktemp -d "$PWD/deps/scene.XXXXXX")
trap 'rm -rf "$stage"' EXIT
if [[ ${1:-} == --portable ]]; then
  mkdir "$stage/src"
  echo 'Package { name: "engine", src: "src", ffi: .Some { value: Ffi { symbols: ["bg_now_ns"] } } }' >"$stage/package.blood"
  # Portable builds never call Dawn. Blood requires a nonempty service type.
  echo 'namespace engine.gpu
extern service Dawn { fn now_ns() -> u64 = "bg_now_ns" }'  >"$stage/src/dawn.blood"
  cp viewport/portable.blood "$stage/src/"
else
  test -f "$repo/engine/third_party/dawn/lib/libwebgpu_dawn.a" || {
    echo 'Set BLOOD_GPU_REPO to a local checkout with engine dependencies installed.' >&2
    exit 1
  }
  grep -q 'fn App.headless_iosurface(' "$repo/engine/src/app.blood" || {
    echo 'Update the local engine checkout: headless IOSurface export is required.' >&2
    exit 1
  }
  cp -R "$repo/engine/"{src,gpu,third_party,package.blood} "$stage/"
  # Keep the codec author and license, omit checkout provenance from local staging.
  sed -E 's/ \([^()]*, MIT\)/ (MIT)/' "$stage/src/png.blood" >"$stage/png"
  mv "$stage/png" "$stage/src/png.blood"
  cp viewport/{metal,studio_shader,motion}.blood "$stage/src/"
  python3 - "$stage/src" <<'PY'
import glob, re, sys
for p in glob.glob(sys.argv[1] + "/*.blood"):
    with open(p, "r", encoding="utf-8") as f:
        s = f.read()
    s = re.sub(r"@derive\(([^)]+)\)\s*\n((?:@repr\([^)]+\)\s+)?(?:pub\s+|priv\s+)?)copy\s+(struct|enum)\b", r"@derive(\1, Copy)\n\2\3", s)
    s = re.sub(r"(?m)^((?:@repr\([^)]+\)\s+)?(?:pub\s+|priv\s+)?)copy\s+(struct|enum)\b", r"@derive(Copy) \1\2", s)
    with open(p, "w", encoding="utf-8") as f:
        f.write(s)
PY
fi
cp viewport/packet.blood "$stage/src/"
rm -rf deps/engine
mv "$stage" deps/engine
