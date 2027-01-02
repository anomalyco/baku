#!/usr/bin/env bash
# Build the standalone SDK in the unprivileged build job. No CLI or Blender prefix.
#
# When BAKU_NATIVE_DIR holds lib/cycles/ or cycles/ (<prefix> or <prefix>/lib from
# tools/ci-build-native.sh), the SDK ships it as lib/cycles/: the standalone
# ba-cycles-worker with its libraries, kernels and colour management, which
# libba_ffi finds beside itself. BAKU_BUNDLE_CYCLES=1 makes a build without it an error.
# Every ELF/Mach-O file in the archive then passes the same portability and
# Python-free gates as libba_ffi, and the smoke program renders with the bundled worker
# from an empty environment.
#
# BLOOD=<blood executable> also checks, lints, builds and runs the shipped Blood
# bindings against the extracted archive.
set -euo pipefail
die() { echo "release-build-lib: $*" >&2; exit 1; }

version=${RELEASE_VERSION:?set RELEASE_VERSION}
[[ "$version" =~ ^[0-9A-Za-z][0-9A-Za-z.-]*$ ]] || die "Invalid version"
case "${PLATFORM:?set PLATFORM}:$(uname -sm)" in
  linux-x64:Linux\ x86_64) lib=libba_ffi.so; ext=tar.zst ;;
  darwin-arm64:Darwin\ arm64)
    lib=libba_ffi.dylib
    ext=tar.xz
    export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-15.0}"
    ;;
  *) die "Expected a native linux-x64 or darwin-arm64 build" ;;
esac
mkdir -p "${1:?usage: release-build-lib.sh <out>}"
out=$(cd "$1" && pwd)
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
name=baku-lib-$version-$PLATFORM
work=$(mktemp -d)
cc_wrap_dir=""
cleanup() {
  rm -rf "$work"
  if [ -n "${cc_wrap_dir:-}" ]; then
    rm -rf "$cc_wrap_dir"
  fi
}
trap cleanup EXIT
pkg=$work/$name
cycles=
if [ -n "${BAKU_NATIVE_DIR:-}" ] && [ -d "$BAKU_NATIVE_DIR/lib/cycles" ]; then
  cycles=$(cd "$BAKU_NATIVE_DIR/lib/cycles" && pwd)
elif [ -n "${BAKU_NATIVE_DIR:-}" ] && [ -d "$BAKU_NATIVE_DIR/cycles" ]; then
  cycles=$(cd "$BAKU_NATIVE_DIR/cycles" && pwd)
elif [ "${BAKU_BUNDLE_CYCLES:-}" = 1 ]; then
  die "BAKU_BUNDLE_CYCLES=1 needs lib/cycles/ or cycles/ in BAKU_NATIVE_DIR"
fi

pinned_blood_ver="$(sed -n 's/^version = "\(.*\)"/\1/p' "$root/tools/blood-toolchain.toml" 2>/dev/null | head -n 1)"
pinned_blood_ver="${pinned_blood_ver:-0.0.30}"
blood_bin="${BLOOD:-${BA_BLOOD_BIN:-}}"
if [ -z "$blood_bin" ]; then
  if [ -x "$HOME/.local/share/blood-$pinned_blood_ver/blood" ]; then
    blood_bin="$HOME/.local/share/blood-$pinned_blood_ver/blood"
  elif [ -x "$HOME/.blood/toolchains/v$pinned_blood_ver/blood" ]; then
    blood_bin="$HOME/.blood/toolchains/v$pinned_blood_ver/blood"
  elif [ -x /opt/blood/blood ]; then
    blood_bin="/opt/blood/blood"
  elif [ -n "${RUNNER_TEMP:-}" ] && [ -x "$RUNNER_TEMP/blood/blood" ]; then
    blood_bin="$RUNNER_TEMP/blood/blood"
  elif command -v blood >/dev/null 2>&1; then
    blood_bin="$(command -v blood)"
  else
    die "blood compiler not found (set BLOOD or install it at /opt/blood/blood)"
  fi
fi
[ -x "$blood_bin" ] || die "blood compiler is not executable: $blood_bin"

if [ "$PLATFORM" = linux-x64 ]; then
  real_cc="${BLOOD_CC:-}"
  if [ -z "$real_cc" ]; then
    for cand in clang clang-21 clang-20 clang-19 clang-18 clang-17 clang-16; do
      if command -v "$cand" >/dev/null 2>&1; then
        real_cc="$(command -v "$cand")"
        break
      fi
    done
  fi
  [ -n "$real_cc" ] || die "no clang compiler found for the BLOOD_CC wrapper"
  cc_wrap_dir="$(mktemp -d "${TMPDIR:-/tmp}/baku-blood-cc.XXXXXX")"
  cat > "$cc_wrap_dir/cc" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
real_cc="${BAKU_BLOOD_REAL_CC:?}"
has_out=0
non_link=0
is_shared=0
out=""
prev_out=0
for arg in "$@"; do
  if [[ "$prev_out" -eq 1 ]]; then
    out="$arg"
    prev_out=0
    continue
  fi
  case "$arg" in
    -c|-S|-E|-M|-MM|-fsyntax-only|--version|-dumpmachine|-dumpversion|-print-*)
      non_link=1
      ;;
    -shared)
      is_shared=1
      ;;
    -o)
      has_out=1
      prev_out=1
      ;;
    -o*)
      has_out=1
      out="${arg#-o}"
      ;;
  esac
done
if [[ "$is_shared" -eq 1 ]]; then
  soname="${BAKU_LINK_SONAME:-}"
  if [[ -z "$soname" && "$(basename -- "$out")" == "libba_ffi.so" ]]; then
    soname="libba_ffi.so"
  fi
  if [[ -n "$soname" ]]; then
    # shellcheck disable=SC2016
    exec "$real_cc" "-Wl,-soname,$soname" -Wl,--enable-new-dtags '-Wl,-rpath,$ORIGIN' "$@"
  fi
  exec "$real_cc" "$@"
fi
if [[ "$has_out" -eq 1 && "$non_link" -eq 0 ]]; then
  # shellcheck disable=SC2016
  exec "$real_cc" -Wl,--enable-new-dtags '-Wl,-rpath,$ORIGIN/../lib:$ORIGIN/lib:$ORIGIN' "$@"
fi
exec "$real_cc" "$@"
EOF
  chmod +x "$cc_wrap_dir/cc"
  export BAKU_BLOOD_REAL_CC="$real_cc"
  export BLOOD_CC="$cc_wrap_dir/cc"
fi

mock_marker='BAKU_FARM_MOCK_HTTP'
if [ -f "$root/blood/ba-farm/cloud_mock.blood" ] && LC_ALL=C grep -aq "$mock_marker" "$root/blood/ba-farm/cloud_mock.blood"; then
  die "blood/ba-farm/cloud_mock.blood contains $mock_marker; restore it before building a release SDK"
fi

blood_args=(--no-color)
if [ "${BLOOD_OFFLINE:-}" = "1" ] || [ "${BLOOD_OFFLINE:-}" = "true" ] || \
   { [ -f "$root/package.lock" ] && [ "${BLOOD_FROZEN:-1}" != "0" ]; }; then
  blood_args+=(--frozen)
fi
if [ -f "$root/package.lock" ] && [ "${BLOOD_OFFLINE:-}" != "1" ] && [ "${BLOOD_OFFLINE:-}" != "true" ]; then
  echo "[release-build-lib] fetching locked Blood packages"
  (
    cd "$root"
    "$blood_bin" --no-color pkg fetch
  ) || die "blood pkg fetch failed"
fi

mkdir -p "$pkg/lib/pkgconfig" "$pkg/include" "$pkg/bindings/blood"
echo "[release-build-lib] building blood/ba-ffi -> $pkg/lib/$lib"
(
  cd "$root"
  BAKU_LINK_SONAME=libba_ffi.so "$blood_bin" "${blood_args[@]}" build blood/ba-ffi --emit cdylib --release -o "$pkg/lib/$lib"
)
[ -f "$pkg/lib/$lib" ] || die "missing built library: $pkg/lib/$lib"
if [ "$PLATFORM" = darwin-arm64 ]; then
  if command -v install_name_tool >/dev/null 2>&1; then
    install_name_tool -id "@rpath/$lib" "$pkg/lib/$lib"
  fi
  codesign --force --sign - "$pkg/lib/$lib"
fi
cp "$root/blood/ba-ffi/include/baku.h" "$pkg/include/"
cp "$root/bindings/blood/"{baku,package,smoke}.blood "$pkg/bindings/blood/"
cp "$root/LICENSE" "$pkg/"
cp "$root/THIRD_PARTY_NOTICES.md" "$pkg/"
cp "$root/blood/ba-blend/LICENSE-DejaVu.txt" "$pkg/"
if [ -n "$cycles" ]; then
  cp -R "$cycles" "$pkg/lib/cycles"
  if [ -n "${BAKU_BLOOD_CYCLES_WORKER:-}" ]; then
    [ -f "$BAKU_BLOOD_CYCLES_WORKER" ] && [ -x "$BAKU_BLOOD_CYCLES_WORKER" ] ||
      die "BAKU_BLOOD_CYCLES_WORKER is missing or not executable: $BAKU_BLOOD_CYCLES_WORKER"
    cp "$BAKU_BLOOD_CYCLES_WORKER" "$pkg/lib/cycles/ba-blood-cycles-worker"
    chmod 0755 "$pkg/lib/cycles/ba-blood-cycles-worker"
  fi
elif [ -n "${BAKU_BLOOD_CYCLES_WORKER:-}" ]; then
  die "BAKU_BLOOD_CYCLES_WORKER requires lib/cycles/ or cycles/ in BAKU_NATIVE_DIR"
fi
cat > "$pkg/lib/pkgconfig/baku.pc" <<EOF
prefix=\${pcfiledir}/../..
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: baku
Description: Baku standalone C ABI
Version: $version
Libs: -L\${libdir} -lba_ffi -Wl,-rpath,\${libdir}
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
[ -z "$(find "$sdk" ! -type f ! -type d -print)" ] || die "Links or special files"

# One ELF or Mach-O file. Keep each inspector's exit status: a failed inspection must fail
# the build. Leaves its dynamic symbols in $syms and its dependencies in $deps.
check_binary() {
  local binary=$1 rel=${1#"$sdk"/} paths path dep linked versions loads
  if [ "$PLATFORM" = linux-x64 ]; then
    syms=$(nm -D "$binary")
    deps=$(readelf -d "$binary")
    if grep -Eq 'NEEDED.*\[[^]]*/|NEEDED.*\[(libX11|libGLX|libGL\.|libOpenGL)' <<< "$deps"; then
      die "Non-portable dependency of $rel: $deps"
    fi
    paths=$(sed -nE 's/.*\((RUNPATH|RPATH)\).*\[(.*)\]/\2/p' <<< "$deps" | tr ':' '\n')
    while IFS= read -r path; do
      case "$path" in "" | \$ORIGIN | \$ORIGIN/*) ;; *) die "Unexpected search path $path in $rel" ;; esac
    done <<< "$paths"
    linked=$(env -u LD_LIBRARY_PATH ldd "$binary")
    case "$(basename "$binary")" in
      *OpenImageDenoise_device_cuda*) linked=$(grep -Ev '^[[:space:]]*libcuda\.so\.1 => not found' <<< "$linked" || true) ;;
      *OpenImageDenoise_device_hip*) linked=$(grep -Ev '^[[:space:]]*libamdhip64\.so(\.[0-9]+)? => not found' <<< "$linked" || true) ;;
      *OpenImageDenoise_device_sycl*) linked=$(grep -Ev '^[[:space:]]*libze_loader\.so(\.[0-9]+)? => not found' <<< "$linked" || true) ;;
    esac
    [[ "$linked" != *"not found"* ]] || die "$rel: $linked"
    versions=$(readelf --version-info "$binary")
    check_floor() {
      local newest
      newest=$(sed -nE "s/.*Name: $1_([0-9.]+).*/\1/p" <<< "$versions" | sort -V | tail -1)
      [ "$(printf '%s\n%s\n' "$newest" "$2" | sort -V | tail -1)" = "$2" ] || die "$rel needs $1_$newest (floor $2)"
    }
    check_floor GLIBC 2.28
    check_floor GLIBCXX 3.4.25
  else
    [ "$(lipo -archs "$binary")" = arm64 ] || die "Expected thin arm64: $rel"
    syms=$(nm -g "$binary")
    deps=$(otool -L "$binary")
    loads=$(otool -l "$binary")
    paths=$(awk '/cmd LC_RPATH/ { r=1 } r && /path / { print $2; r=0 }' <<< "$loads")
    while IFS= read -r path; do
      case "$path" in "" | @loader_path | @loader_path/* | @executable_path | @executable_path/*) ;; *) die "Unexpected search path $path in $rel" ;; esac
    done <<< "$paths"
    while IFS= read -r dep; do
      case "$dep" in /usr/lib/* | /System/* | @rpath/* | @loader_path/*) ;; *) die "Unexpected dependency $dep of $rel" ;; esac
    done <<< "$(awk 'NR > 1 {print $1}' <<< "$deps")"
  fi
  if grep -Eq '(^|[[:space:]])_?(Py[A-Z_]|BPY_|boost.*python)' <<< "$syms" ||
     grep -Ei 'libpython|Python\.framework' <<< "$deps"; then
    die "Python symbols or dependencies in $rel"
  fi
}

# The worker's closure is its own: every library a file under lib/cycles loads is the
# system's or ships in lib/cycles/lib, and none of it is a Blender shared library or Python.
is_binary() {
  case "$(head -c 4 "$1" | od -An -tx1 | tr -d ' \n')" in
    7f454c46 | cffaedfe | cefaedfe | cafebabe | feedface | feedfacf) return 0 ;;
  esac
  return 1
}

check_cycles() {
  local dir=$sdk/lib/cycles binary dep plugin count=0
  [ -f "$dir/ba-cycles-worker" ] && [ -x "$dir/ba-cycles-worker" ] && is_binary "$dir/ba-cycles-worker" ||
    die "No lib/cycles/ba-cycles-worker executable"
  if [ -e "$dir/ba-blood-cycles-worker" ]; then
    [ -f "$dir/ba-blood-cycles-worker" ] && [ -x "$dir/ba-blood-cycles-worker" ] && is_binary "$dir/ba-blood-cycles-worker" ||
      die "lib/cycles/ba-blood-cycles-worker is empty or not an executable"
    blood_reported=$(env -i PATH=/usr/bin:/bin HOME="$work/check" "$dir/ba-blood-cycles-worker" --version --features 2>&1) ||
      die "lib/cycles/ba-blood-cycles-worker failed --version --features: $blood_reported"
    echo "$blood_reported"
  fi
  [ -s "$dir/colormanagement/config.ocio" ] || die "No lib/cycles/colormanagement/config.ocio"
  # The denoiser loads its CPU device at run time: no import names it, so the file itself
  # has to be a library.
  compgen -G "$dir/lib/*OpenImageDenoise_device_cpu*" > /dev/null || die "No OIDN CPU plugin in lib/cycles/lib"
  for plugin in "$dir"/lib/*OpenImageDenoise_device_cpu*; do
    [ -f "$plugin" ] && is_binary "$plugin" || die "${plugin#"$sdk"/} is not a library"
  done
  if [ "$PLATFORM" = linux-x64 ]; then
    [ -s "$dir/lib/kernel_optix.ptx.zst" ] || die "No Cycles GPU kernels in lib/cycles/lib"
  else
    [ -d "$dir/source/kernel/device/metal" ] || die "No Metal kernel sources in lib/cycles/source"
  fi
  [ -z "$(find "$dir" -mindepth 1 -print | { grep -iE '/(lib)?(baku|bf_|blender|usd_)[^/]*$' || true; })" ] ||
    die "Blender shared library in lib/cycles"
  while IFS= read -r binary; do
    is_binary "$binary" || continue
    check_binary "$binary"
    count=$((count + 1))
    if [ "$PLATFORM" = linux-x64 ]; then
      deps=$(sed -nE 's/.*\(NEEDED\).*\[(.*)\]/\1/p' <<< "$deps")
    else
      deps=$(awk 'NR > 1 {print $1}' <<< "$deps" | grep -Ev '^(/usr/lib/|/System/)' || true)
    fi
    while IFS= read -r dep; do
      # What every glibc system has, with GCC's runtime as Blender itself requires it.
      case "$dep" in
        "" | ld-linux-x86-64.so.2 | libc.so.6 | libm.so.6 | libdl.so.2 | libpthread.so.0 | librt.so.1 | \
        libgcc_s.so.1 | libstdc++.so.6) continue ;;
      esac
      case "$(basename "$binary"):$dep" in
        *OpenImageDenoise_device_cuda*:libcuda.so.1 | \
        *OpenImageDenoise_device_hip*:libamdhip64.so | *OpenImageDenoise_device_hip*:libamdhip64.so.* | \
        *OpenImageDenoise_device_sycl*:libze_loader.so | *OpenImageDenoise_device_sycl*:libze_loader.so.*) continue ;;
      esac
      # A plain name on Linux, one name below the loader's own directory on macOS.
      dep=${dep#@rpath/}
      dep=${dep#@loader_path/}
      case "$dep" in */* | "" | . | ..) die "${binary#"$sdk"/} imports $dep from outside lib/cycles/lib" ;; esac
      [ -f "$dir/lib/$dep" ] && is_binary "$dir/lib/$dep" ||
        die "${binary#"$sdk"/} needs $dep, which is not a library in lib/cycles/lib"
    done <<< "$deps"
  done < <(find "$dir" -type f)
  [ "$count" -ge 2 ] || die "Only $count binaries inspected in lib/cycles"
  echo "lib/cycles: $count binaries portable and Python-free; $(du -sh "$dir" | cut -f1) unpacked"
}

check_binary "$file"
if [ "$PLATFORM" = darwin-arm64 ]; then
  [ "$(otool -D "$file" | tail -1)" = "@rpath/$lib" ] || die "Wrong install name"
  while IFS= read -r dep; do
    case "$dep" in /usr/lib/* | /System/* | "@rpath/$lib") ;; *) die "Unexpected dependency $dep" ;; esac
  done <<< "$(awk 'NR > 1 {print $1}' <<< "$deps")"
fi
for symbol in ba_last_error ba_bytes_free ba_scene_new ba_host_api ba_host_lookup ba_fluid_step_ns ba_render_bsg1_with_options; do
  grep -Eq " T _?$symbol$" <<< "$syms" || die "Missing export $symbol"
done
if LC_ALL=C grep -aq "$mock_marker" "$file"; then
  die "SDK library contains $mock_marker: $file"
fi
for doc in LICENSE THIRD_PARTY_NOTICES.md LICENSE-DejaVu.txt include/baku.h; do
  [ -s "$sdk/$doc" ] || die "Missing or empty $doc in SDK"
done
if [ -n "$cycles" ]; then check_cycles; fi

if command -v pkg-config >/dev/null; then
  PKG_CONFIG_PATH="$sdk/lib/pkgconfig" pkg-config --validate baku
fi
# A real scene round trip without requiring a GPU on the build runner. With the worker in
# the archive, also a CPU render: nothing names the worker, so the library has to find the
# one beside it, and the program checks every pixel it gets back.
# The rpath comes from baku.pc alone, so the program runs from an empty environment.
if command -v pkg-config >/dev/null; then
  cc -std=c11 "$root/blood/ba-ffi/tests/sdk_smoke.c" \
    $(PKG_CONFIG_PATH="$sdk/lib/pkgconfig" pkg-config --cflags --libs baku) -lm -o smoke
else
  cc -std=c11 -I"$sdk/include" "$root/blood/ba-ffi/tests/sdk_smoke.c" -L"$sdk/lib" -lba_ffi \
    -Wl,-rpath,"$sdk/lib" -lm -o smoke
fi
env -i PATH=/usr/bin:/bin HOME="$PWD" ./smoke ${cycles:+render}
if [ -n "${BLOOD:-}" ]; then
  blood="$sdk/blood"
  mkdir -p "$blood"
  cp "$sdk"/bindings/blood/*.blood "$blood/"
  (
    cd "$blood"
    "$BLOOD" load .
    "$BLOOD" check
    "$BLOOD" lint
    LIBRARY_PATH="$sdk/lib" "$BLOOD" build baku.main -o smoke
    if [ "$PLATFORM" = linux-x64 ]; then
      env -i PATH=/usr/bin:/bin HOME="$PWD" LD_LIBRARY_PATH="$sdk/lib" ./smoke
    else
      env -i PATH=/usr/bin:/bin HOME="$PWD" ./smoke
    fi
  )
  [ -z "$cycles" ] || [ -s "$blood/beauty.exr" ] || die "The Blood smoke did not render with the bundled worker"
  echo "Blood bindings: checked, linted, built and run with $("$BLOOD" --version)"
fi
mv "$archive" "$out/"
ls -l "$out/$name.$ext"