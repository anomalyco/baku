#!/usr/bin/env bash
# Builds the unified ba binary in release mode, stamped with RELEASE_VERSION (BAKU_VERSION), and
# packs it with the native bundle from BAKU_NATIVE_DIR (<prefix> or <prefix>/lib built by
# tools/ci-build-native.sh) as one relocatable prefix:
#
#   bin/ba                   single pure-Blood executable (tools/build-blood-host.sh --no-lib)
#                            with blood/ba-daemon (`ba daemon serve`) and blood/ba-ffi linked
#                            statically; finds sibling runtime assets in ../lib wherever unpacked
#                            (no ba-daemon binary/symlink; libba_ffi ships only in baku-lib SDK)
#   lib/cycles/              the standalone ba-cycles-worker with its own libraries, GPU kernels
#                            (or Metal kernel sources on macOS) and colour management
#   lib/edit/                private FFmpeg 8 runtime (libba_media) loaded by ba edit
#   lib/license/             third-party attribution, including the vendored ufbx license
#   skills/baku/             the Blood SDK agent skill (bindings/blood/SKILL.md + references/)
#   bindings/blood/          the bundled Blood 0.0.30 SDK (*.blood, references/, examples/)
#
# into <out>/baku-<version>-<platform>.tar.zst (Linux) or .tar.xz (macOS, whose tar reads no zstd).
# It refuses the package when any executable or library in it searches an absolute directory for
# libraries, when (Linux) one needs a newer glibc or libstdc++ than RHEL 8's (Blender's own floor:
# glibc 2.28), when a required library (edit/libba_media) is missing from its exact runtime path,
# is empty or not an ELF/Mach-O object, or does not export the ABI symbols it is loaded for, when
# fewer than five binaries were inspected at all (nothing inspected is a failure, not a pass),
# when any ELF/Mach-O file carries a Python/boost::python symbol or links a versioned libpython
# (or Python.framework), when (Linux) a binary links X11/GL/OpenGL or has an unresolved
# dependency, when the package carries CPython at all (a python directory, a libpython, a .py,
# .pyc, .pyo, python3* or __pycache__), when the skill is missing, when lib/cycles lacks the
# worker, its colour management, denoiser plugin or kernels, holds a Blender shared library, or
# loads a library that is neither the system's nor in lib/cycles/lib, or when the packed
# `ba --version`, `ba daemon serve --help` or `ba-cycles-worker --version`, run from a copy elsewhere,
# fails or doesn't name the version.
#
# Every symbol/dependency check captures the producer's output and checks its exit status before
# grepping: `nm ... | grep -q` under `set -o pipefail` gets SIGPIPE (141) on an early match and
# silently passes. `--verify-gates [known-python-binary]` runs the gate's own positive and
# negative controls (symbol, dependency, payload, Cycles bundle and required-library matchers,
# plus a real binary when one is given, or BA_PYTHON_CONTROL): the positives prove detections
# still fire, the negatives prove the gate refuses 0-byte decoys or incomplete bundles, so a gate
# that inspects zero binaries can never pass. Both have to hold for --verify-gates to exit 0.
#
# usage: tools/release-build.sh <out>
#        tools/release-build.sh --verify-gates [known-python-binary]
# Environment: RELEASE_VERSION, PLATFORM (linux-x64 or darwin-arm64), BAKU_NATIVE_DIR,
#              BLOOD (optional path to the Blood compiler for tools/build-blood-host.sh),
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
# Exact runtime paths inside the lib tree (libba_ffi ships strictly in the baku-lib SDK).
REQUIRED_LIBS=(edit/libba_media)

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
# file with a valid ELF/Mach-O header that exports the symbols it is loaded for.
check_required_lib() {
  local root=$1 rel=$2 label ext_ path dump names req sym missing=""
  ext_="$(shlib_ext)"
  label="${rel}.${ext_}"
  path="${root}/${label}"
  case "${rel}" in
    edit/libba_media) req='^avcodec_version$ ^avformat_version$ ^avutil_version$' ;;
    *)                req='' ;;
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

# The CLI bundle ships one unified `ba` binary (with blood/ba-daemon and blood/ba-ffi linked
# statically). Neither a separate ba-daemon binary/symlink nor libba_ffi may appear in it.
check_no_ffi_lib() {
  local dir=$1 file
  while IFS= read -r -d '' file; do
    add_bad "unexpected SDK library in CLI package: ${file#"$dir"/}"
  done < <(find "$dir" \( -name 'libba_ffi*' -o -name 'ba_ffi.*' \) -print0 2>/dev/null)
  while IFS= read -r -d '' file; do
    add_bad "unexpected separate daemon binary in CLI package: ${file#"$dir"/}"
  done < <(find "$dir" \( -name 'ba-daemon' -o -name 'ba-daemon.*' \) -print0 2>/dev/null)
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
      case "$base" in
        ba|libba_media.*)
          n="$(count_matches "$deps" 'NEEDED.*\[libba_ffi')"
          [ "$n" -eq 0 ] || add_bad "$rel dynamically links libba_ffi: $(sample_matches "$deps" 'NEEDED.*\[libba_ffi' 2 | tr -s ' ' | tr '\n' ' ')"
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
      case "$base" in
        ba|libba_media.*)
          n="$(count_matches "$deps" 'libba_ffi')"
          [ "$n" -eq 0 ] || add_bad "$rel dynamically links libba_ffi: $(sample_matches "$deps" 'libba_ffi' 2 | tr -s ' ' | tr '\n' ' ')"
          ;;
      esac
      ;;
  esac
}

# The standalone Cycles worker in <dir> (lib/cycles): the executable and what it loads at
# runtime, no Blender shared libraries, and a closure of its own. Every library a binary in
# it needs is the system's or sits in <dir>/lib. The package scan covers search paths, the
# glibc floors and Python for these files like any other.
check_cycles_bundle() {
  local dir=$1 file rel deps dep pattern n
  if [ ! -f "$dir/ba-cycles-worker" ] || [ ! -x "$dir/ba-cycles-worker" ] || ! is_binary "$dir/ba-cycles-worker"; then
    add_bad "lib/cycles/ba-cycles-worker is missing, empty or not an executable"
    return
  fi
  if [ -e "$dir/ba-blood-cycles-worker" ] || [ -L "$dir/ba-blood-cycles-worker" ]; then
    if [ ! -f "$dir/ba-blood-cycles-worker" ] || [ -L "$dir/ba-blood-cycles-worker" ] || [ ! -x "$dir/ba-blood-cycles-worker" ] || ! is_binary "$dir/ba-blood-cycles-worker"; then
      add_bad "lib/cycles/ba-blood-cycles-worker is empty, a link, or not an executable"
    fi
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
    linux-x64)
      [ -s "$dir/lib/kernel_optix.ptx.zst" ] || add_bad "no Cycles GPU kernels in lib/cycles/lib"
      for pattern in 'kernel_sm_*.cubin.zst' 'kernel_compute_*.ptx.zst' 'kernel_optix*.ptx.zst' 'kernel_gfx*.fatbin.zst'; do
        compgen -G "$dir/lib/$pattern" > /dev/null || add_bad "no Cycles kernels $pattern in lib/cycles/lib"
      done
      ;;
    *) [ -d "$dir/source/kernel/device/metal" ] || add_bad "no Metal kernel sources in lib/cycles/source" ;;
  esac
  while IFS= read -r file; do
    add_bad "lib/cycles/${file#"$dir"/}: Blender shared library in the worker package"
  done < <(find "$dir" -mindepth 1 -print | { grep -iE '/(lib)?(baku|bf_|blender|usd_)[^/]*$' || true; })
  while IFS= read -r file; do
    is_binary "$file" || continue
    rel="lib/cycles/${file#"$dir"/}"
    case "${platform}" in
      linux-x64)
        if ! deps="$(readelf -d "$file" 2>&1)"; then
          add_bad "$rel: readelf -d failed: $(printf '%s' "$deps" | sed -n '1p')"
          continue
        fi
        n="$(count_matches "$deps" "$BANNED_SO_RE")"
        [ "$n" -eq 0 ] || add_bad "$rel links X11/GL/OpenGL: $(sample_matches "$deps" "$BANNED_SO_RE" 2 | tr -s ' ' | tr '\n' ' ')"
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
      case "$(basename "$file"):$dep" in
        *OpenImageDenoise_device_cuda*:libcuda.so.1 | \
        *OpenImageDenoise_device_hip*:libamdhip64.so | *OpenImageDenoise_device_hip*:libamdhip64.so.* | \
        *OpenImageDenoise_device_sycl*:libze_loader.so | *OpenImageDenoise_device_sycl*:libze_loader.so.*) continue ;;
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
  while IFS= read -r -d '' file; do
    rel="${file#"$dir"/}"
    case "$rel" in
      lib/license/spdx/Python-2.0.txt) continue ;;
    esac
    add_bad "Python payload in the package: $rel"
  done < <(find "$dir" \( -name '*.py' -o -name '*.pyc' -o -name '*.pyo' \
             -o -name 'libpython*' -o -name 'python3*' -o -name '__pycache__' \
             -o \( -type d -name 'python' \) \) -print0 2>/dev/null)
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
  mkdir -p "$tmp/lib/edit" "$tmp/bin" "$tmp/lib/__pycache__" "$tmp/lib/python" "$tmp/lib/license/spdx"
  : > "$tmp/lib/mod.py"
  : > "$tmp/lib/__pycache__/mod.cpython-313.pyc"
  : > "$tmp/lib/libpython3.13.so"
  : > "$tmp/bin/python3.13"
  : > "$tmp/lib/libba_ffi.$(shlib_ext)"
  : > "$tmp/bin/ba-daemon"
  : > "$tmp/lib/license/spdx/Python-2.0.txt"
  saved="$bad"
  bad=""
  check_required_binaries "$tmp/lib" 2>/dev/null
  check_no_ffi_lib "$tmp"
  check_cycles_bundle "$tmp/lib/cycles"
  scan_python_payload "$tmp"
  n="$(printf '%s\n' "$bad" | grep -c . || true)"
  if [ "$n" -ge 10 ] && [ "$(count_matches "$bad" 'unexpected SDK library in CLI package')" -eq 1 ] && \
     [ "$(count_matches "$bad" 'unexpected separate daemon binary in CLI package')" -eq 1 ]; then
    echo "  ok: tree scan flags $n expected findings (missing edit/libba_media, stray libba_ffi/ba-daemon, missing lib/cycles + Python payloads)"
  else
    echo "  FAILED: tree scan found $n/10 expected findings in the fixture tree" >&2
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
  # right paths. The gate must refuse it, and the refusal must come from its own decision,
  # not from a crashed helper: both are checked here.
  fake="$(mktemp -d)"
  fake_ext="$(shlib_ext)"
  local rel required=${#REQUIRED_LIBS[@]}
  mkdir -p "$fake/edit"
  for rel in "${REQUIRED_LIBS[@]}"; do : > "$fake/$rel.$fake_ext"; done
  saved="$bad"
  bad=""
  check_required_binaries "$fake" 2>/dev/null
  n="$(count_matches "$bad" '.')"
  bad="$saved"
  if ( bad=""; check_required_binaries "$fake" >/dev/null 2>&1; gate_accepts ); then
    echo "  FAILED: the required-library gate accepted 0-byte libraries ($n/$required findings)" >&2
    failures=$((failures + 1))
  elif [ "$n" -lt "$required" ]; then
    echo "  FAILED: 0-byte libraries produced only $n/$required required-library findings" >&2
    failures=$((failures + 1))
  else
    echo "  ok: all $required empty .$fake_ext libraries rejected (edit/libba_media)"
  fi
  rm -rf "$fake"

  # Negative control: a lib/cycles whose worker is a 0-byte file, and one whose worker (this
  # shell, a real binary) lacks resources, has an empty OIDN plugin or carries a Blender shared
  # library. All must be refused.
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
  # A 0-byte file with the plugin's name and a decoy Blender shared library.
  mkdir "$fake/bare/lib"
  : > "$fake/bare/lib/libOpenImageDenoise_device_cpu.$(shlib_ext)"
  : > "$fake/bare/lib/libbf_blenkernel.$(shlib_ext)"
  bad=""
  check_cycles_bundle "$fake/bare"
  flagged=$((flagged + $(count_matches "$bad" 'the OIDN CPU plugin is not a library|Blender shared library in the worker package')))
  bad="$saved"
  if [ "$n" -eq 1 ] && [ "$flagged" -eq 4 ]; then
    echo "  ok: lib/cycles with an empty worker, missing resources, empty plugin or Blender shared library is rejected"
  else
    echo "  FAILED: the lib/cycles gate accepted an empty worker ($n/1) or a broken bundle ($flagged/4)" >&2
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
    echo "        positive control, for example a system libpython shared library"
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
native=${BAKU_NATIVE_DIR:?set BAKU_NATIVE_DIR}
if [ -d "$native/lib/cycles" ]; then
  native="$native/lib"
fi
[ -d "$native/cycles" ] || die "no cycles/ in $native (set BAKU_NATIVE_DIR to the ci-build-native.sh prefix)"
[ -d "$native/edit" ] || die "no edit/ in $native (set BAKU_NATIVE_DIR to the ci-build-native.sh prefix)"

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
if [ "$platform" = linux-x64 ]; then
  # tools/build-blood-host.sh uses patchelf as a fallback to ensure $ORIGIN/../lib RUNPATH.
  command -v patchelf >/dev/null 2>&1 || die "patchelf is required on Linux to set \$ORIGIN/../lib rpath"
fi

stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
host="$stage/blood-host"
BAKU_VERSION="$v" BLOOD_FROZEN=1 "$root/tools/build-blood-host.sh" --strip --no-lib --out "$host"

pkg="$stage/$name"
mkdir -p "$pkg/bin" "$pkg/lib"
cp "$host/bin/ba" "$pkg/bin/"
cp -a "$native/." "$pkg/lib/"
if [ -n "${BAKU_BLOOD_CYCLES_WORKER:-}" ]; then
  [ -f "$BAKU_BLOOD_CYCLES_WORKER" ] && [ -x "$BAKU_BLOOD_CYCLES_WORKER" ] && is_binary "$BAKU_BLOOD_CYCLES_WORKER" ||
    die "BAKU_BLOOD_CYCLES_WORKER is missing or not an executable binary: $BAKU_BLOOD_CYCLES_WORKER"
  cp "$BAKU_BLOOD_CYCLES_WORKER" "$pkg/lib/cycles/ba-blood-cycles-worker"
  chmod 0755 "$pkg/lib/cycles/ba-blood-cycles-worker"
fi
cp LICENSE "$pkg/LICENSE"
# Vendored third-party attribution ships with every tarball.
ufbx_license="$root/blood/ufbx-write/LICENSE-ufbx.txt"
[ -f "$ufbx_license" ] || die "vendored ufbx license missing: blood/ufbx-write/LICENSE-ufbx.txt"
dejavu_license="$root/blood/ba-blend/LICENSE-DejaVu.txt"
[ -f "$dejavu_license" ] || die "vendored DejaVu license missing: blood/ba-blend/LICENSE-DejaVu.txt"
notices="$root/THIRD_PARTY_NOTICES.md"
[ -f "$notices" ] || die "third-party notices missing: THIRD_PARTY_NOTICES.md"
mkdir -p "$pkg/lib/license"
cp "$ufbx_license" "$pkg/lib/license/ufbx-write-LICENSE.txt"
cp "$dejavu_license" "$pkg/lib/license/LICENSE-DejaVu.txt"
cp "$notices" "$pkg/lib/license/THIRD_PARTY_NOTICES.md"
cp "$notices" "$pkg/THIRD_PARTY_NOTICES.md"
# The Blood SDK agent skill (~/.local/share/baku/skills/baku) and bundled Blood SDK files.
mkdir -p "$pkg/skills/baku" "$pkg/bindings/blood"
cp "$root/bindings/blood/SKILL.md" "$pkg/skills/baku/SKILL.md"
cp -R "$root/bindings/blood/references" "$pkg/skills/baku/references"
cp "$root"/bindings/blood/*.blood "$pkg/bindings/blood/"
cp "$root/bindings/blood/SKILL.md" "$pkg/bindings/blood/SKILL.md"
cp -R "$root/bindings/blood/references" "$pkg/bindings/blood/references"
cp -R "$root/bindings/blood/examples" "$pkg/bindings/blood/examples"

# ---- Portability gates ------------------------------------------------------------------------
[ -s "$pkg/skills/baku/SKILL.md" ] || add_bad "no skills/baku/SKILL.md"
[ -s "$pkg/bindings/blood/film.blood" ] || add_bad "no bindings/blood/film.blood"
[ -s "$pkg/lib/license/ufbx-write-LICENSE.txt" ] || add_bad "no lib/license/ufbx-write-LICENSE.txt"
[ -s "$pkg/lib/license/LICENSE-DejaVu.txt" ] || add_bad "no lib/license/LICENSE-DejaVu.txt"
[ -s "$pkg/lib/license/THIRD_PARTY_NOTICES.md" ] || add_bad "no lib/license/THIRD_PARTY_NOTICES.md"
[ -s "$pkg/LICENSE" ] || add_bad "no LICENSE"
[ -s "$pkg/THIRD_PARTY_NOTICES.md" ] || add_bad "no THIRD_PARTY_NOTICES.md"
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

# A package that produced no binaries (or fewer than its executables, Cycles worker/plugin and
# required libraries) must never pass: zero inspected is a failure, not "nothing to complain about".
minimum=$((3 + ${#REQUIRED_LIBS[@]}))
if [ "$platform" = linux-x64 ]; then
  [ "$elves" -ge "$minimum" ] || add_bad "only $elves ELF files inspected (at least $minimum required)"
else
  [ "$machos" -ge "$minimum" ] || add_bad "only $machos Mach-O files inspected (at least $minimum required)"
fi

# Required libraries, no stray SDK libba_ffi, Python-free payload scan, and the standalone Cycles worker bundle.
check_required_binaries "$pkg/lib"
check_no_ffi_lib "$pkg"
scan_python_payload "$pkg"
check_cycles_bundle "$pkg/lib/cycles"
gate_accepts || die "the package failed the release gates:$(printf '\n%s' "$bad" | sed -n '1,40p')"

if [ "$platform" = linux-x64 ]; then
  echo "Checked $elves ELF files: search paths relative, glibc 2.28 and libstdc++ 3.4.25 at most,"
  echo "  no Python/boost::python symbols or libpython dependencies, required libraries present."
  echo "Cycles kernels: $(find "$pkg/lib/cycles/lib" -name 'kernel_*' -type f | wc -l) files in lib/cycles/lib."
  readelf -d "$pkg/bin/ba" | grep -E 'RUNPATH|RPATH' || true
else
  echo "Checked $machos Mach-O files: search paths relative, links only the system and the package,"
  echo "  no Python/boost::python symbols or Python.framework/libpython, required libraries present."
  otool -l "$pkg/bin/ba" | grep -A2 LC_RPATH || true
fi
echo "No CPython: no python directory, no libpython, no .py/.pyc/.pyo/python3*/__pycache__; vendored licenses included."

# The packed ba (CLI and `ba daemon serve`) and ba-cycles-worker, run from a copy at another path with nothing
# inherited: no LD_LIBRARY_PATH/DYLD_*, no builder's HOME. They must resolve their runtime from
# the copy alone and report exactly this release.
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
rc=0
daemon_reported="$(env -i PATH=/usr/bin:/bin HOME="$moved/home" "$moved/$name/bin/ba" daemon serve --help 2>&1)" || rc=$?
if [ "$rc" -ne 0 ]; then
  die "the packed 'ba daemon serve --help' does not run from $moved/$name in an empty environment (rc $rc): $(printf '%s' "$daemon_reported" | sed -n '1,3p' | tr '\n' ' ')"
fi
[ "$(printf '%s\n' "$daemon_reported" | sed -n '1p')" = "ba-daemon $v" ] ||
  die "'ba daemon serve --help' did not start with 'ba-daemon $v'"
rc=0
reported="$(env -i PATH=/usr/bin:/bin HOME="$moved/home" "$moved/$name/lib/cycles/ba-cycles-worker" --version --features 2>&1)" || rc=$?
if [ "$rc" -ne 0 ]; then
  die "the packed ba-cycles-worker does not run from $moved/$name in an empty environment (rc $rc): $(printf '%s' "$reported" | sed -n '1,3p' | tr '\n' ' ')"
fi
echo "$reported"
if [ -e "$moved/$name/lib/cycles/ba-blood-cycles-worker" ]; then
  rc=0
  blood_reported="$(env -i PATH=/usr/bin:/bin HOME="$moved/home" "$moved/$name/lib/cycles/ba-blood-cycles-worker" --version --features 2>&1)" || rc=$?
  if [ "$rc" -ne 0 ]; then
    die "the packed ba-blood-cycles-worker does not run from $moved/$name in an empty environment (rc $rc): $(printf '%s' "$blood_reported" | sed -n '1,3p' | tr '\n' ' ')"
  fi
  echo "$blood_reported"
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