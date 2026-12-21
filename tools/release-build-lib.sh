#!/usr/bin/env bash
# Build the standalone SDK in the unprivileged build job. No CLI or Blender prefix.
set -euo pipefail
die() { echo "release-build-lib: $*" >&2; exit 1; }

version=${RELEASE_VERSION:?set RELEASE_VERSION}
[[ "$version" =~ ^[0-9A-Za-z][0-9A-Za-z.-]*$ ]] || die "Invalid version"
case "${PLATFORM:?set PLATFORM}:$(uname -sm)" in
  linux-x64:Linux\ x86_64) lib=libba_ffi.so; ext=tar.zst ;;
  darwin-arm64:Darwin\ arm64) lib=libba_ffi.dylib; ext=tar.xz ;;
  *) die "Expected a native linux-x64 or darwin-arm64 build" ;;
esac
mkdir -p "${1:?usage: release-build-lib.sh <out>}"
out=$(cd "$1" && pwd)
cd "$(dirname "$0")/.."
name=baku-lib-$version-$PLATFORM
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
pkg=$work/$name

CARGO_PROFILE_RELEASE_OPT_LEVEL=s CARGO_PROFILE_RELEASE_LTO=thin \
  CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 CARGO_PROFILE_RELEASE_STRIP=symbols \
  cargo build --locked --release -p ba-ffi
mkdir -p "$pkg/lib/pkgconfig" "$pkg/include" "$pkg/bindings/blood"
cp "${CARGO_TARGET_DIR:-target}/release/$lib" "$pkg/lib/"
cp crates/ba-ffi/include/baku.h "$pkg/include/"
cp crates/ba-ffi/bindings/blood/{baku,package,smoke}.blood "$pkg/bindings/blood/"
cp LICENSE "$pkg/"
cat > "$pkg/lib/pkgconfig/baku.pc" <<EOF
prefix=\${pcfiledir}/../..
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: baku
Description: Baku standalone C ABI
Version: $version
Libs: -L\${libdir} -lba_ffi
Cflags: -I\${includedir}
EOF

# Check the actual archive in a second directory, before handing it to the release jobs.
mkdir "$work/check"
archive=$work/$name.$ext
if [ "$PLATFORM" = linux-x64 ]; then
  tar -C "$work" --sort=name --owner=0 --group=0 --numeric-owner -cf - "$name" |
    zstd -19 -T4 -q -o "$archive"
  zstd -dcq "$archive" | tar -C "$work/check" -xf -
else
  COPYFILE_DISABLE=1 tar -C "$work" --uid 0 --gid 0 --options xz:compression-level=9,xz:threads=0 -cJf "$archive" "$name"
  tar -C "$work/check" -xJf "$archive"
fi
cd "$work/check"
sdk=$PWD/$name
file=$sdk/lib/$lib
[ -z "$(find "$sdk" \( -iname '*.py*' -o -iname '*python*' \) -print)" ] || die "Python payload"

# Keep each inspector's exit status: a failed inspection must fail the build.
if [ "$PLATFORM" = linux-x64 ]; then
  syms=$(nm -D "$file")
  deps=$(readelf -d "$file")
  if grep -Eq 'NEEDED.*\[[^]]*/|NEEDED.*\[(libX11|libGLX|libGL\.|libOpenGL)' <<< "$deps"; then
    die "Non-portable dependency: $deps"
  fi
  paths=$(sed -nE 's/.*\((RUNPATH|RPATH)\).*\[(.*)\]/\2/p' <<< "$deps" | tr ':' '\n')
  while IFS= read -r path; do
    case "$path" in "" | \$ORIGIN | \$ORIGIN/*) ;; *) die "Unexpected search path $path" ;; esac
  done <<< "$paths"
  linked=$(env -u LD_LIBRARY_PATH ldd "$file")
  [[ "$linked" != *"not found"* ]] || die "$linked"
  versions=$(readelf --version-info "$file")
  check_floor() {
    local newest
    newest=$(sed -nE "s/.*Name: $1_([0-9.]+).*/\1/p" <<< "$versions" | sort -V | tail -1)
    [ "$(printf '%s\n%s\n' "$newest" "$2" | sort -V | tail -1)" = "$2" ] || die "Needs $1_$newest (floor $2)"
  }
  check_floor GLIBC 2.28
  check_floor GLIBCXX 3.4.25
else
  [ "$(lipo -archs "$file")" = arm64 ] || die "Expected thin arm64"
  [ "$(otool -D "$file" | tail -1)" = "@rpath/$lib" ] || die "Wrong install name"
  syms=$(nm -g "$file")
  deps=$(otool -L "$file")
  loads=$(otool -l "$file")
  paths=$(awk '/cmd LC_RPATH/ { r=1 } r && /path / { print $2; r=0 }' <<< "$loads")
  while IFS= read -r path; do
    case "$path" in "" | @loader_path | @loader_path/* | @executable_path | @executable_path/*) ;; *) die "Unexpected search path $path" ;; esac
  done <<< "$paths"
  while IFS= read -r dep; do
    case "$dep" in /usr/lib/* | /System/* | "@rpath/$lib") ;; *) die "Unexpected dependency $dep" ;; esac
  done <<< "$(awk 'NR > 1 {print $1}' <<< "$deps")"
fi
for symbol in ba_last_error ba_scene_new ba_fluid_step_ns ba_render_bsg1_with_options; do
  grep -Eq " T _?$symbol$" <<< "$syms" || die "Missing export $symbol"
done
if grep -Eq '(^|[[:space:]])_?(Py[A-Z_]|BPY_|boost.*python)' <<< "$syms" ||
   grep -Ei 'libpython|Python\.framework' <<< "$deps"; then
  die "Python symbols or dependencies"
fi

if command -v pkg-config >/dev/null; then
  PKG_CONFIG_PATH="$sdk/lib/pkgconfig" pkg-config --validate baku
fi
# A real scene round trip without requiring a GPU on the build runner.
cat > smoke.c <<'EOF'
#include <baku.h>
int main(void) {
  BaScene scene;
  return ba_scene_new(&scene) || ba_scene_save_blend(scene, "sdk.blend") ||
         ba_scene_free(scene) || ba_scene_open_blend("sdk.blend", &scene) ||
         ba_scene_free(scene);
}
EOF
cc -std=c11 -I"$sdk/include" smoke.c -L"$sdk/lib" -lba_ffi \
  -Wl,-rpath,"$sdk/lib" -o smoke
env -i PATH=/usr/bin:/bin HOME="$PWD" ./smoke
mv "$archive" "$out/"
ls -l "$out/$name.$ext"
