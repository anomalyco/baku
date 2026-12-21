#!/usr/bin/env bash
# Builds ba and ba-daemon in release mode against the lib in BAKU_LIB_DIR, stamped with
# RELEASE_VERSION (BAKU_VERSION), and packs them with the lib as one prefix:
#
#   bin/ba, bin/ba-daemon    executables; they find the lib in ../lib ($ORIGIN/../lib on Linux,
#                            @loader_path/../lib on macOS), wherever the prefix is unpacked
#   lib/                     the lib tree: libbaku, Blender's libraries in lib/lib (OpenUSD
#                            included) and its data dir (5.3/: datafiles, Cycles kernels; no
#                            Python)
#   lib/edit/                private FFmpeg 8 runtime loaded by ba edit
#   lib/cycles/              the standalone ba-cycles-worker with its own libraries, kernels and
#                            colour management, when the lib holds cycles/ (tools/ci-build-lib.sh
#                            with BAKU_BUNDLE_CYCLES=1; that variable makes a lib without it an
#                            error here)
#   lib/license/             third-party attribution, including the vendored ufbx license
#   skills/baku/             the agent skill (.opencode/skills/baku), which the README's setup
#                            has agents copy
#
# into <out>/baku-<version>-<platform>.tar.zst (Linux) or .tar.xz (macOS, whose tar reads no zstd).
# It refuses the package when any executable or library in it searches an absolute directory for
# libraries, when (Linux) one needs a newer glibc or libstdc++ than RHEL 8's (Blender's own floor:
# glibc 2.28), when a required library (including edit/libba_media) is
# missing from its exact runtime path, is empty or not an ELF/Mach-O object, or does not export
# the ABI symbols it is loaded for (a 0-byte decoy with the right name used to pass), when fewer
# than six binaries were inspected at all (nothing inspected is a failure, not a pass), when
# any ELF/Mach-O file carries a Python/boost::python symbol or links a versioned libpython (or
# Python.framework), when (Linux) libbaku or libusd_ms links X11/GL/OpenGL/Vulkan or has an
# unresolved dependency, when it carries CPython at all (a 5.3/python tree, a libpython, a .py,
# .pyc, .pyo, python3* or __pycache__), when the skill is missing, when lib/cycles lacks the
# worker, its colour management, denoiser plugin or kernels, holds Blender or libbaku, or loads
# a library that is neither the system's nor in lib/cycles/lib, or when the packed
# `ba --version` or `ba-cycles-worker --version`, run from a copy elsewhere, fails or doesn't
# name the version.
#
# Every symbol/dependency check captures the producer's output and checks its exit status before
# grepping: `nm ... | grep -q` under `set -o pipefail` gets SIGPIPE (141) on an early match and
# silently passes. `--verify-gates [known-python-binary]` runs the gate's own positive and
# negative controls (symbol, dependency, payload and required-library matchers, plus a real
# binary when one is given, or BA_PYTHON_CONTROL): the positives prove detections still fire (a
# stock Python-linked libusd_ms.so must be caught), the negatives prove the gate refuses a
# package that ships 0-byte files instead of the libraries, so a gate that inspects zero binaries can
# never pass. Both have to hold for --verify-gates to exit 0.
#
# usage: tools/release-build.sh <out>
#        tools/release-build.sh --verify-gates [known-python-binary]
# Environment: RELEASE_VERSION, PLATFORM (linux-x64 or darwin-arm64), BAKU_LIB_DIR,
#              BAKU_BUNDLE_CYCLES (1 requires lib/cycles),
#              BA_PYTHON_CONTROL (optional control binary for --verify-gates).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
die() { echo "release-build: $*" >&2; exit 1; }
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 2; }

# ---------------------------------------------------------------------------
# Gate helpers (shared by the release gate and its own controls)
# ---------------------------------------------------------------------------
PY_SYM_RE='(^|[[:space:]])(_?Py[A-Z_]|BPY_|PyInit_|boost.*python)'
PY_DEP_SO_RE='NEEDED.*\[libpython[0-9.]*\.so'
PY_DEP_DYLIB_RE='libpython[0-9.]*\.dylib|/Python\.framework/'
BANNED_SO_RE='NEEDED.*\[(libX11|libGLX|libGL\.|libOpenGL)'
# Exact runtime paths inside the lib tree (the flat WITH_BAKU_LIB install layout: the shim at the
# lib root, OpenUSD and the native KTX bridge under lib/).
REQUIRED_LIBS=(libbaku lib/libusd_ms lib/libbf_intern_ktx_bridge edit/libba_media)

bad=""
add_bad() {
  bad="$bad
$*"
}

count_matches() { local n; n="$(printf '%s\n' "$1" | grep -cE "$2" || true)"; printf '%s' "${n:-0}"; }
sample_matches() { printf '%s\n' "$1" | grep -E "$2" | sed -n "1,$3p" || true; }
is_binary() {
  local magic
  magic="$(head -c 4 "$1" 2>/dev/null | od -An -tx1 | tr -d ' \n')"
  case "${magic}" in
    7f454c46|cffaedfe|cefaedfe|cafebabe|feedface|feedfacf) return 0 ;;
  esac
  return 1
}

# The shared-library extension the package's own platform uses; the tree is laid out the same on
# both platforms, only the suffix differs.
shlib_ext() {
  case "${platform:-$(uname -s)}" in
    darwin-arm64|Darwin) printf 'dylib' ;;
    *)                   printf 'so' ;;
  esac
}

# The gate's decision, as a process status: 0 accepts the package, 1 refuses it (any finding).
gate_accepts() { [ -z "$bad" ]; }

# A required library is the exact runtime file, not a file whose name matches: a non-empty regular
# file with a valid ELF/Mach-O header that exports the symbols it is loaded for. The name-only
# check this replaces accepted three zero-byte decoys named libbaku.so, libusd_ms.so and
# libbf_intern_ktx_bridge.so and inspected 0 binaries.
check_required_lib() {
  local root=$1 rel=$2 label ext_ path dump names req sym missing=""
  ext_="$(shlib_ext)"
  label="${rel}.${ext_}"
  path="${root}/${label}"
  case "${rel}" in
    libbaku)                     req='^ba_init$ ^ba_abi_manifest$' ;;
    lib/libusd_ms)               req='UsdStage' ;;
    lib/libbf_intern_ktx_bridge) req='^decodeFromFile$ ^encodeToFile$' ;;
    edit/libba_media)            req='^avcodec_version$ ^avformat_version$ ^avutil_version$' ;;
    *)                           req='' ;;
  esac
  if [ ! -e "${path}" ]; then
    echo "release-build: required library ${label} is missing from $root" >&2
    return 1
  fi
  if [ ! -f "${path}" ]; then
    echo "release-build: required library ${label} is not a regular file" >&2
    return 1
  fi
  if [ ! -s "${path}" ]; then
    echo "release-build: required library ${label} is empty (0 bytes)" >&2
    return 1
  fi
  if ! is_binary "${path}"; then
    echo "release-build: required library ${label} is not an ELF/Mach-O binary" >&2
    return 1
  fi
  case "${platform}" in
    darwin-arm64)
      if [ "$rel" = edit/libba_media ]; then
        # A cache hit bypasses the codec linker. Reject a wrong-architecture
        # object, an executable or a link even if it exports the same symbols.
        [ ! -L "$path" ] && [ "$(lipo -archs "$path")" = arm64 ] &&
          [[ "$(file -b "$path")" == "Mach-O 64-bit dynamically linked shared library arm64"* ]] ||
          { add_bad "$label is not a regular arm64 Mach-O dylib"; return 1; }
      fi
      if ! dump="$(nm -g "${path}" 2>&1)"; then
        add_bad "${rel}: nm -g failed: $(printf '%s' "${dump}" | sed -n '1p')"
        return 1
      fi
      ;;
    *)
      if ! dump="$(nm -D "${path}" 2>&1)"; then
        add_bad "${rel}: nm -D failed: $(printf '%s' "${dump}" | sed -n '1p')"
        return 1
      fi
      ;;
  esac
  # Defined exports only (an undefined import is not an export); Mach-O's leading underscore is
  # stripped so one pattern matches both platforms.
  names="$(printf '%s\n' "${dump}" | awk 'NF >= 2 { t = $(NF - 1); if (t != "U" && t != "u" && t != "w" && t != "v") { n = $NF; sub(/^_/, "", n); print n } }')"
  for sym in ${req}; do
    [ "$(count_matches "${names}" "${sym}")" -gt 0 ] || missing="${missing} ${sym}"
  done
  if [ -n "${missing}" ]; then
    add_bad "${rel}: required library does not export:$(printf '%s' "${missing}" | sed 's/\^//g; s/\$//g')"
    return 1
  fi
  return 0
}

check_required_binaries() {
  local root=$1 rel
  for rel in "${REQUIRED_LIBS[@]}"; do
    check_required_lib "$root" "$rel" || add_bad "${rel}.$(shlib_ext): required library missing, empty, not a binary, or missing its ABI exports"
  done
}

# One ELF or Mach-O file. All nm/readelf/otool/ldd output is captured first; the exit status is
# checked on its own, then the captured text is grepped.
scan_binary_file() {
  local file=$1 rel=$2 base syms deps n ldd_out
  base="$(basename "$file")"
  case "${platform}" in
    linux-x64)
      if ! syms="$(nm -D "$file" 2>&1)"; then
        add_bad "$rel: nm -D failed: $(printf '%s' "$syms" | sed -n '1p')"
        return
      fi
      n="$(count_matches "$syms" "$PY_SYM_RE")"
      [ "$n" -eq 0 ] || add_bad "$rel exposes $n CPython/boost::python symbol(s): $(sample_matches "$syms" "$PY_SYM_RE" 2 | tr -s ' ' | tr '\n' ' ')"
      if ! deps="$(readelf -d "$file" 2>&1)"; then
        add_bad "$rel: readelf -d failed: $(printf '%s' "$deps" | sed -n '1p')"
        return
      fi
      n="$(count_matches "$deps" "$PY_DEP_SO_RE")"
      [ "$n" -eq 0 ] || add_bad "$rel links libpython: $(sample_matches "$deps" "$PY_DEP_SO_RE" 2 | tr -s ' ' | tr '\n' ' ')"
      # The required libraries own their whole link closure: the shim, OpenUSD and the KTX bridge
      # the glTF path loads at runtime (which the name-only closure check used to skip).
      case "$base" in
        libbaku.*|libusd_ms.*|libbf_intern_ktx_bridge.*)
          n="$(count_matches "$deps" "$BANNED_SO_RE")"
          [ "$n" -eq 0 ] || add_bad "$rel links X11/GL/OpenGL: $(sample_matches "$deps" "$BANNED_SO_RE" 2 | tr -s ' ' | tr '\n' ' ')"
          case "$deps" in
            *NEEDED*)
              if ! ldd_out="$(env -u LD_LIBRARY_PATH ldd "$file" 2>&1)"; then
                add_bad "$rel: ldd failed: $(printf '%s' "$ldd_out" | sed -n '1p')"
              else
                n="$(count_matches "$ldd_out" 'not found')"
                [ "$n" -eq 0 ] || add_bad "$rel has $n unresolved dependenc(ies): $(sample_matches "$ldd_out" 'not found' 3 | tr -s ' ' | tr '\n' ' ')"
              fi
              ;;
          esac
          ;;
      esac
      ;;
    darwin-arm64)
      if ! syms="$(nm -g "$file" 2>&1)"; then
        add_bad "$rel: nm -g failed: $(printf '%s' "$syms" | sed -n '1p')"
        return
      fi
      n="$(count_matches "$syms" "$PY_SYM_RE")"
      [ "$n" -eq 0 ] || add_bad "$rel exposes $n CPython/boost::python symbol(s): $(sample_matches "$syms" "$PY_SYM_RE" 2 | tr -s ' ' | tr '\n' ' ')"
      if ! deps="$(otool -L "$file" 2>&1)"; then
        add_bad "$rel: otool -L failed: $(printf '%s' "$deps" | sed -n '1p')"
        return
      fi
      n="$(count_matches "$deps" "$PY_DEP_DYLIB_RE")"
      [ "$n" -eq 0 ] || add_bad "$rel links Python: $(sample_matches "$deps" "$PY_DEP_DYLIB_RE" 2 | tr -s ' ' | tr '\n' ' ')"
      ;;
  esac
}

# The standalone Cycles worker in <dir> (lib/cycles): the executable and what it loads at
# runtime, nothing of Blender or libbaku, and a closure of its own. Every library a binary in
# it needs is the system's or sits in <dir>/lib, never one of libbaku's beside it. The package
# scan covers search paths, the glibc floors and Python for these files like any other.
check_cycles_bundle() {
  local dir=$1 file rel deps dep
  if [ ! -f "$dir/ba-cycles-worker" ] || [ ! -x "$dir/ba-cycles-worker" ] || ! is_binary "$dir/ba-cycles-worker"; then
    add_bad "lib/cycles/ba-cycles-worker is missing, empty or not an executable"
    return
  fi
  [ -s "$dir/colormanagement/config.ocio" ] || add_bad "no lib/cycles/colormanagement/config.ocio"
  # The denoiser loads its CPU device at run time: no import names it, so the file itself
  # has to be a library.
  compgen -G "$dir/lib/*OpenImageDenoise_device_cpu*" > /dev/null || add_bad "no OIDN CPU plugin in lib/cycles/lib"
  for file in "$dir"/lib/*OpenImageDenoise_device_cpu*; do
    [ ! -e "$file" ] || { [ -f "$file" ] && is_binary "$file"; } ||
      add_bad "lib/cycles/${file#"$dir"/}: the OIDN CPU plugin is not a library"
  done
  case "${platform}" in
    linux-x64) [ -s "$dir/lib/kernel_optix.ptx.zst" ] || add_bad "no Cycles GPU kernels in lib/cycles/lib" ;;
    *) [ -d "$dir/source/kernel/device/metal" ] || add_bad "no Metal kernel sources in lib/cycles/source" ;;
  esac
  while IFS= read -r file; do
    add_bad "lib/cycles/${file#"$dir"/}: Blender or libbaku in the worker package"
  done < <(find "$dir" \( -iname 'baku*' -o -iname 'libbaku*' -o -iname 'bf_*' -o -iname 'libbf_*' \
             -o -iname 'blender*' -o -iname 'libblender*' \) -print)
  while IFS= read -r file; do
    is_binary "$file" || continue
    rel="lib/cycles/${file#"$dir"/}"
    case "${platform}" in
      linux-x64)
        if ! deps="$(readelf -d "$file" 2>&1)"; then
          add_bad "$rel: readelf -d failed: $(printf '%s' "$deps" | sed -n '1p')"
          continue
        fi
        deps="$(printf '%s\n' "$deps" | sed -nE 's/.*\(NEEDED\).*\[(.*)\]/\1/p')"
        ;;
      *)
        if ! deps="$(otool -L "$file" 2>&1)"; then
          add_bad "$rel: otool -L failed: $(printf '%s' "$deps" | sed -n '1p')"
          continue
        fi
        deps="$(printf '%s\n' "$deps" | awk 'NR > 1 { print $1 }' | { grep -Ev '^(/usr/lib/|/System/)' || true; })"
        ;;
    esac
    while IFS= read -r dep; do
      # What every glibc system has, with GCC's runtime as Blender itself requires it.
      case "$dep" in
        "" | ld-linux-x86-64.so.2 | libc.so.6 | libm.so.6 | libdl.so.2 | libpthread.so.0 | librt.so.1 | \
        libgcc_s.so.1 | libstdc++.so.6) continue ;;
      esac
      # A plain name on Linux, one name below the loader's own directory on macOS.
      dep=${dep#@rpath/}
      dep=${dep#@loader_path/}
      case "$dep" in
        */* | "" | . | ..) add_bad "$rel imports $dep from outside lib/cycles/lib" ;;
        *)
          { [ -f "$dir/lib/$dep" ] && is_binary "$dir/lib/$dep"; } ||
            add_bad "$rel needs $dep, which is not a library in lib/cycles/lib"
          ;;
      esac
    done <<< "$deps"
  done < <(find "$dir" -type f)
}

scan_python_payload() {
  local dir=$1 file rel
  [ ! -e "$dir/lib/5.3/python" ] || add_bad "lib/5.3/python in the package: the lib ships a Python interpreter"
  while IFS= read -r -d '' file; do
    rel="${file#"$dir"/}"
    case "$rel" in
      lib/license/spdx/Python-2.0.txt) continue ;;
    esac
    add_bad "Python payload in the package: $rel"
  done < <(find "$dir" \( -name '*.py' -o -name '*.pyc' -o -name '*.pyo' \
             -o -name 'libpython*' -o -name 'python3*' -o -name '__pycache__' \) -print0 2>/dev/null)
}

# ---------------------------------------------------------------------------
# Positive and negative controls for the gate itself
# ---------------------------------------------------------------------------
verify_gates() {
  local control=${1:-${BA_PYTHON_CONTROL:-}} failures=0 tmp saved n flagged syms fake fake_ext
  if [ -z "${platform:-}" ]; then
    case "$(uname -s)" in
      Darwin) platform=darwin-arm64 ;;
      *) platform=linux-x64 ;;
    esac
  fi
  echo "release-build --verify-gates: controls for the Python-free gate (${platform})"


  local fake_syms='0000000000000000 T Py_Initialize
                 U _PyImport_ImportModule
                 U _PyEval_EvalCode
                 U PyInit__foo
0000000000000000 T BPY_app_agent
0000000000000000 T boost_python_module_init'
  n="$(count_matches "$fake_syms" "$PY_SYM_RE")"
  if [ "$n" -ge 5 ]; then
    echo "  ok: symbol matcher flags $n known Python/boost::python symbol(s) (defined and undefined)"
  else
    echo "  FAILED: symbol matcher caught $n/5 known Python/boost::python symbols" >&2
    failures=$((failures + 1))
  fi
  local clean_syms='0000000000000000 T VectorInit
0000000000000000 T numpy_init
0000000000000000 T bpy_context_get'
  n="$(count_matches "$clean_syms" "$PY_SYM_RE")"
  if [ "$n" -eq 0 ]; then
    echo "  ok: symbol matcher leaves non-Python symbols alone"
  else
    echo "  FAILED: symbol matcher flagged $n non-Python symbol(s)" >&2
    failures=$((failures + 1))
  fi

  n="$(count_matches ' 0x0000000000000001 (NEEDED)             Shared library: [libpython3.13.so.1.0]
 0x0000000000000002 (NEEDED)             Shared library: [libc.so.6]' "$PY_DEP_SO_RE")"
  if [ "$n" -eq 1 ]; then
    echo "  ok: dependency matcher flags the versioned libpython3.13.so.1.0 name"
  else
    echo "  FAILED: dependency matcher caught $n/1 versioned libpython dependency" >&2
    failures=$((failures + 1))
  fi

  tmp="$(mktemp -d)"
  mkdir -p "$tmp/lib/lib" "$tmp/bin" "$tmp/lib/__pycache__" "$tmp/lib/license/spdx"
  : > "$tmp/lib/mod.py"
  : > "$tmp/lib/__pycache__/mod.cpython-313.pyc"
  : > "$tmp/lib/libpython3.13.so"
  : > "$tmp/bin/python3.13"
  : > "$tmp/lib/license/spdx/Python-2.0.txt"
  saved="$bad"
  bad=""
  check_required_binaries "$tmp"
  scan_python_payload "$tmp"
  n="$(printf '%s\n' "$bad" | grep -c . || true)"
  if [ "$n" -ge 7 ]; then
    echo "  ok: tree scan flags $n expected findings (missing required libraries + Python payloads)"
  else
    echo "  FAILED: tree scan found $n/7 expected findings in the fixture tree" >&2
    failures=$((failures + 1))
  fi
  if [ "$(count_matches "$bad" 'Python-2\.0\.txt')" -gt 0 ]; then
    echo "  FAILED: tree scan flagged the exempt SPDX license text" >&2
    failures=$((failures + 1))
  else
    echo "  ok: tree scan exempts lib/license/spdx/Python-2.0.txt"
  fi
  bad="$saved"
  rm -rf "$tmp"

  # Negative control: all required libraries as 0-byte files with the right names at the
  # right paths. The name-only required-library check this replaces inspected 0 ELF/Mach-O files
  # and passed exactly such a tree ("libbaku, libusd_ms and bf_intern_ktx_bridge present"). The
  # gate must refuse it, and the refusal must come from its own decision, not from a crashed
  # helper: both are checked here.
  fake="$(mktemp -d)"
  fake_ext="$(shlib_ext)"
  local rel required=${#REQUIRED_LIBS[@]}
  mkdir -p "$fake/lib" "$fake/edit"
  for rel in "${REQUIRED_LIBS[@]}"; do : > "$fake/$rel.$fake_ext"; done
  saved="$bad"
  bad=""
  check_required_binaries "$fake" 2>/dev/null
  n="$(count_matches "$bad" '.')"
  bad="$saved"
  # The decision itself must be a non-zero status, taken in a clean subshell: 0-byte files may
  # never be "present" libraries, however many the tree holds.
  if ( bad=""; check_required_binaries "$fake" >/dev/null 2>&1; gate_accepts ); then
    echo "  FAILED: the required-library gate accepted 0-byte libraries ($n/$required findings)" >&2
    failures=$((failures + 1))
  elif [ "$n" -lt "$required" ]; then
    echo "  FAILED: 0-byte libraries produced only $n/$required required-library findings" >&2
    failures=$((failures + 1))
  else
    echo "  ok: all $required empty .$fake_ext libraries rejected, including edit/libba_media"
  fi
  rm -rf "$fake"

  # Negative control: a lib/cycles whose worker is a 0-byte file, and one whose worker (this
  # shell, a real binary) has none of its resources. Both must be refused.
  fake="$(mktemp -d)"
  mkdir -p "$fake/empty" "$fake/bare"
  : > "$fake/empty/ba-cycles-worker"
  chmod 755 "$fake/empty/ba-cycles-worker"
  cp "$(command -v bash)" "$fake/bare/ba-cycles-worker"
  saved="$bad"
  bad=""
  check_cycles_bundle "$fake/empty"
  n="$(count_matches "$bad" 'ba-cycles-worker is missing, empty or not an executable')"
  bad=""
  check_cycles_bundle "$fake/bare"
  flagged="$(count_matches "$bad" 'config\.ocio|no OIDN CPU plugin')"
  # A 0-byte file with the plugin's name, which no import and no test run would ever load.
  mkdir "$fake/bare/lib"
  : > "$fake/bare/lib/libOpenImageDenoise_device_cpu.$(shlib_ext)"
  bad=""
  check_cycles_bundle "$fake/bare"
  flagged=$((flagged + $(count_matches "$bad" 'the OIDN CPU plugin is not a library')))
  bad="$saved"
  if [ "$n" -eq 1 ] && [ "$flagged" -eq 3 ]; then
    echo "  ok: lib/cycles with an empty worker, without its resources or with an empty plugin is rejected"
  else
    echo "  FAILED: the lib/cycles gate accepted an empty worker ($n/1) or a bare one ($flagged/3)" >&2
    failures=$((failures + 1))
  fi
  rm -rf "$fake"

  if [ -n "$control" ]; then
    [ -f "$control" ] || { echo "  FAILED: control binary $control does not exist" >&2; exit 1; }
    if [ "${platform}" = linux-x64 ]; then
      syms="$(nm -D "$control" 2>&1)" || die "nm -D failed on the control binary $control"
    else
      syms="$(nm -g "$control" 2>&1)" || die "nm -g failed on the control binary $control"
    fi
    n="$(count_matches "$syms" "$PY_SYM_RE")"
    if [ "$n" -lt 1 ]; then
      echo "  FAILED: positive control $control has no Python symbols to catch" >&2
      failures=$((failures + 1))
    fi
    saved="$bad"
    bad=""
    scan_binary_file "$control" "$(basename "$control")"
    flagged="$(printf '%s\n' "$bad" | grep -c . || true)"
    if [ "$flagged" -ge 1 ]; then
      echo "  ok: positive control $control: $n Python symbol(s) caught, $flagged gate finding(s)"
    else
      echo "  FAILED: the gate passed a known-Python binary $control (it must fail closed)" >&2
      failures=$((failures + 1))
    fi
    bad="$saved"
  else
    echo "  note: pass a known-Python binary (or set BA_PYTHON_CONTROL) to run the binary-level"
    echo "        positive control, for example Blender's stock libusd_ms.so"
  fi

  if [ "$failures" -ne 0 ]; then
    echo "release-build --verify-gates: $failures control(s) FAILED" >&2
    return 1
  fi
  echo "release-build --verify-gates: all controls passed; the gate fails closed"
  return 0
}

[ $# -ge 1 ] || usage
if [ "$1" = "--verify-gates" ]; then
  shift
  verify_gates "${1:-}"
  exit $?
fi
[ $# -eq 1 ] || usage
out=$1

# ---- Package ----------------------------------------------------------------------------------
v=${RELEASE_VERSION:?set RELEASE_VERSION}
lib=${BAKU_LIB_DIR:?set BAKU_LIB_DIR}
env_platform=${PLATFORM:?set PLATFORM}
case "$env_platform" in
  linux-x64)
    [ "$(uname -s)" = Linux ] || die "build $env_platform on Linux"
    platform=linux-x64
    ext=tar.zst
    ;;
  darwin-arm64)
    [ "$(uname -s)" = Darwin ] || die "build $env_platform on macOS"
    platform=darwin-arm64
    ext=tar.xz
    ;;
  *) die "unknown platform $env_platform" ;;
esac
name="baku-$v-$platform"

# The version ba --version and the daemon report: BAKU_VERSION at build time, so the tree stays
# as committed and the commit stamp clean.
cd "$root"
BAKU_VERSION="$v" cargo build --release --locked -p ba-cli -p ba-daemon
target="${CARGO_TARGET_DIR:-$root/target}/release"

stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
pkg="$stage/$name"
mkdir -p "$pkg/bin" "$pkg/lib"
cp "$target/ba" "$target/ba-daemon" "$pkg/bin/"
cp -a "$lib/." "$pkg/lib/"
# What Blender's install puts beside a blender executable this package doesn't have, and the
# header only builds use.
rm -rf "$pkg/lib/include" "$pkg/lib/blender-launcher" "$pkg/lib/blender.desktop" \
  "$pkg/lib/blender.svg" "$pkg/lib/blender-symbolic.svg" "$pkg/lib/blender-system-info.sh" \
  "$pkg/lib/blender-thumbnailer"
cp LICENSE "$pkg/LICENSE"
# Vendored third-party attribution ships with every tarball.
ufbx_license="$root/crates/ufbx-write/vendor/LICENSE"
[ -f "$ufbx_license" ] || die "vendored ufbx license missing: crates/ufbx-write/vendor/LICENSE"
mkdir -p "$pkg/lib/license"
cp "$ufbx_license" "$pkg/lib/license/ufbx-write-LICENSE.txt"
# The agent skill the README's setup points at (~/.local/share/baku/skills/baku).
mkdir -p "$pkg/skills"
cp -R .opencode/skills/baku "$pkg/skills/baku"

# ---- Portability gates ------------------------------------------------------------------------
[ -s "$pkg/skills/baku/SKILL.md" ] || add_bad "no skills/baku/SKILL.md"
# Links stay inside the package (a repeated local install can leave absolute self-links).
while IFS= read -r link; do
  case "$(readlink "$link")" in /* | *..*) add_bad "${link#"$pkg/"} links to $(readlink "$link")" ;; esac
done < <(find "$pkg" -type l)

elves=0
machos=0
if [ "$platform" = linux-x64 ]; then
  newest() { tr ' ' '\n' | { grep -o "^$1[0-9.]*[0-9]" || true; } | sed "s/^$1//" | sort -uV | tail -1; }
  newer() { [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | tail -1)" != "$2" ]; }
  while IFS= read -r file; do
    is_binary "$file" || continue
    elves=$((elves + 1))
    rel=${file#"$pkg/"}
    # Every search path must be relative to the file itself.
    if ! paths_out="$(readelf -d "$file" 2>&1)"; then
      add_bad "$rel: readelf -d failed: $(printf '%s' "$paths_out" | sed -n '1p')"
      continue
    fi
    paths="$(printf '%s\n' "$paths_out" | sed -n 's/.*(\(RUNPATH\|RPATH\)).*\[\(.*\)\]/\2/p' | tr ':' '\n')"
    while IFS= read -r p; do
      case "$p" in "" | '$ORIGIN' | '$ORIGIN/'*) ;; *) add_bad "$rel searches $p" ;; esac
    done <<< "$paths"
    # objdump's exit status is its own: a failed disassembly is a failed gate, not "no symbols".
    if ! objdump_out="$(objdump -T "$file" 2>&1)"; then
      add_bad "$rel: objdump -T failed: $(printf '%s' "$objdump_out" | sed -n '1p')"
      continue
    fi
    symbols="$(printf '%s\n' "$objdump_out" | awk '{ for (i = 1; i <= NF; i++) if ($i ~ /^\(?GLIBC/) print $i }' | tr -d '()' | tr '\n' ' ')"
    glibc="$(newest GLIBC_ <<< "$symbols")"
    glibcxx="$(newest GLIBCXX_ <<< "$symbols")"
    if [ -n "$glibc" ] && newer "$glibc" 2.28; then add_bad "$rel needs GLIBC_$glibc (floor 2.28)"; fi
    if [ -n "$glibcxx" ] && newer "$glibcxx" 3.4.25; then add_bad "$rel needs GLIBCXX_$glibcxx (floor 3.4.25)"; fi
    scan_binary_file "$file" "$rel"
  done < <(find "$pkg" -type f)
else
  while IFS= read -r file; do
    is_binary "$file" || continue
    machos=$((machos + 1))
    rel=${file#"$pkg/"}
    if ! load_out="$(otool -l "$file" 2>&1)"; then
      add_bad "$rel: otool -l failed: $(printf '%s' "$load_out" | sed -n '1p')"
      continue
    fi
    while IFS= read -r p; do
      case "$p" in "" | @loader_path | @loader_path/* | @executable_path | @executable_path/*) ;; *) add_bad "$rel searches $p" ;; esac
    done <<< "$(printf '%s\n' "$load_out" | awk '/cmd LC_RPATH/ { r = 1 } r && /path / { print $2; r = 0 }')"
    if ! deps_out="$(otool -L "$file" 2>&1)"; then
      add_bad "$rel: otool -L failed: $(printf '%s' "$deps_out" | sed -n '1p')"
      continue
    fi
    while IFS= read -r dep; do
      case "$dep" in /usr/lib/* | /System/* | @rpath/* | @loader_path/* | @executable_path/*) ;; *) add_bad "$rel links $dep" ;; esac
    done <<< "$(printf '%s\n' "$deps_out" | tail -n +2 | awk '{ print $1 }')"
    scan_binary_file "$file" "$rel"
  done < <(find "$pkg" -type f)
fi

# A package that produced no binaries (or fewer than its required libraries plus the two
# executables) must never pass: zero inspected is a failure, not "nothing to complain about".
minimum=$((2 + ${#REQUIRED_LIBS[@]}))
if [ "$platform" = linux-x64 ]; then
  [ "$elves" -ge "$minimum" ] || add_bad "only $elves ELF files inspected (at least $minimum required)"
else
  [ "$machos" -ge "$minimum" ] || add_bad "only $machos Mach-O files inspected (at least $minimum required)"
fi

# Required libraries, then the Python-free gate over every binary and the whole tree.
check_required_binaries "$pkg/lib"
scan_python_payload "$pkg"
if [ -d "$pkg/lib/cycles" ]; then
  check_cycles_bundle "$pkg/lib/cycles"
elif [ "${BAKU_BUNDLE_CYCLES:-}" = 1 ]; then
  add_bad "BAKU_BUNDLE_CYCLES=1, but $lib has no cycles/"
fi
gate_accepts || die "the package failed the release gates:$(printf '\n%s' "$bad" | sed -n '1,40p')"

if [ "$platform" = linux-x64 ]; then
  echo "Checked $elves ELF files: search paths relative, glibc 2.28 and libstdc++ 3.4.25 at most,"
  echo "  no Python/boost::python symbols or libpython dependencies, required libraries present."
  # Cycles on NVIDIA and AMD GPUs needs the official kernels (build-blender.sh installs them).
  kernels="$pkg/lib/5.3/scripts/addons_core/cycles/lib"
  for pattern in 'kernel_sm_*.cubin.zst' 'kernel_compute_*.ptx.zst' 'kernel_optix*.ptx.zst' 'kernel_gfx*.fatbin.zst'; do
    compgen -G "$kernels/$pattern" > /dev/null || die "no Cycles kernels $pattern in lib/5.3/scripts/addons_core/cycles/lib"
  done
  echo "Cycles kernels: $(find "$kernels" -name 'kernel_*' -type f | wc -l) files."
  readelf -d "$pkg/bin/ba-daemon" | grep -E 'RUNPATH|RPATH|NEEDED.*blender' || true
else
  echo "Checked $machos Mach-O files: search paths relative, links only the system and the package,"
  echo "  no Python/boost::python symbols or Python.framework/libpython, required libraries present."
  otool -l "$pkg/bin/ba-daemon" | grep -A2 LC_RPATH || true
fi
echo "No CPython: no 5.3/python, no libpython, no .py/.pyc/.pyo/python3*/__pycache__; vendored licenses included."

# The packed ba, run from a copy at another path with nothing inherited: no BAKU_LIB_DIR, no
# LD_LIBRARY_PATH/DYLD_*, no builder's HOME. It must resolve its libraries from the copy alone and
# report exactly this release: a version that does not start with "ba $v " or that carries the
# dirty-tree suffix is not this package.
moved="$stage/moved"
mkdir "$moved"
cp -a "$pkg" "$moved/"
mkdir -p "$moved/home"
rc=0
reported="$(env -i PATH=/usr/bin:/bin HOME="$moved/home" "$moved/$name/bin/ba" --version 2>&1)" || rc=$?
if [ "$rc" -ne 0 ]; then
  die "the packed ba does not run from $moved/$name in an empty environment (rc $rc): $(printf '%s' "$reported" | sed -n '1,3p' | tr '\n' ' ')"
fi
echo "$reported"
case "$reported" in
  *-dirty*) die "ba --version says '$reported': the packed binary is a dirty build, not this release" ;;
esac
case "$reported" in
  "ba $v "*) ;;
  *) die "ba --version says '$reported', not 'ba $v ...'" ;;
esac
# The bundled worker, from the same copy and the same empty environment: its libraries and
# resources resolve from lib/cycles alone.
if [ -d "$pkg/lib/cycles" ]; then
  rc=0
  reported="$(env -i PATH=/usr/bin:/bin HOME="$moved/home" "$moved/$name/lib/cycles/ba-cycles-worker" --version --features 2>&1)" || rc=$?
  if [ "$rc" -ne 0 ]; then
    die "the packed ba-cycles-worker does not run from $moved/$name in an empty environment (rc $rc): $(printf '%s' "$reported" | sed -n '1,3p' | tr '\n' ' ')"
  fi
  echo "$reported"
fi

# ---- Archive ----------------------------------------------------------------------------------
mkdir -p "$out"
if [ "$ext" = tar.zst ]; then
  tar -C "$stage" --sort=name --owner=0 --group=0 --numeric-owner -cf - "$name" |
    zstd -19 -T0 -q -o "$out/$name.$ext"
else
  COPYFILE_DISABLE=1 tar -C "$stage" --uid 0 --gid 0 --options xz:compression-level=9,xz:threads=0 -cJf "$out/$name.$ext" "$name"
fi
echo "$out/$name.$ext: $(du -h "$out/$name.$ext" | cut -f1) ($(du -sh "$pkg" | cut -f1) unpacked)"