#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
#
# build-usd-nopy.sh - reproducible Python-free / GL-free / X11-free / Vulkan-free
#                     OpenUSD 26.08 monolithic library (libusd_ms) for Baku's
#                     no-python branch.
#
# Why this exists
# ---------------
# Blender 5.3 ships a Python- and GL-enabled USD built into its dependency tree.
# A no-python Baku does not need (and must not carry) libpython, boost::python,
# libGL/libX11 or libvulkan, and it must not require a Python interpreter at
# build or run time. This script rebuilds USD 26.08 from the same upstream
# tarball with the same patches, the same internal namespace and the same
# dependency tree as Blender, but with every optional backend that pulls in
# Python / GL / X11 / Vulkan / Metal disabled.
#
# Result (identical ABI surface to Blender's USD, so both can coexist in one
# process thanks to the distinct internal namespace):
#   $WORKDIR/install/lib/libusd_ms.so      (Linux)
#   $WORKDIR/install/lib/libusd_ms.dylib   (macOS)
#   $WORKDIR/install/include/pxr/...       headers (namespace-rewritten)
#   $WORKDIR/install/lib/usd/*/plugInfo.json   plugin descriptors
#   $WORKDIR/install/plugin/...            plugin registry
#
# The build is done against an *overlay* dependency directory that symlinks every
# subdirectory of Blender's read-only lib dir except `usd`, which points at this
# build's install prefix. Nothing in Blender's tree is written to.
#
# Usage
#   ./build-usd-nopy.sh [-c|--clean] [-n|--no-verify] [-C|--configure-only] [-h|--help]
#
# Environment (all optional, defaults detect the platform)
#   USD_TARBALL      upstream tarball. Default: $WORKDIR/usd-v26.08.tar.gz;
#                    falls back to ~/work/usd-nogl-spike/usd-v26.08.tar.gz and
#                    finally downloads from GitHub and checks the MD5.
#   BLENDER_LIBDIR   Blender 5.3 prebuilt deps (read only). Auto-detected.
#   WORKDIR          build root. Default: ~/work/no-python/usd-nopy
#   PREFIX           install prefix. Default: $WORKDIR/install
#   LIBDIR_OVERLAY   drop-in lib dir with `usd` -> $PREFIX.
#                    Default: <parent of WORKDIR>/libdir-<platform>
#   JOBS             parallel compile jobs. Default: 8 (Linux), 10 (macOS)
#   NICE_LEVEL       niceness for the build. Default: 19 (Linux), 10 (macOS)
#   PATCHDIR         Blender build_environment/patches (required: USD must be
#                    built without Boost, exactly like Blender's copy)
#
# Reproducibility notes
#   * Source is the pristine Pixar tarball (MD5 333b9530b83bf74036af45d25bdaa4a0),
#     patched with the same seven patches Blender applies, in the same order,
#     plus removal of vk_mem_alloc.h (Blender does this too; the Vulkan patches
#     leave an empty file that would shadow the real header).
#   * Build type Release, -O2 -DNDEBUG, C++20, monolithic, shared.
#   * The full cmake command line is echoed and stored in $WORKDIR/build-report.txt.
#
# Known upstream behaviour (USD 26.08, not a bug in this recipe)
# --------------------------------------------------------------
# With GL, Metal and Vulkan all OFF, USD sets PXR_BUILD_GPU_SUPPORT=OFF
# (cmake/defaults/Options.cmake), and two plugins return early on that:
#   pxr/imaging/plugin/hioOiio/CMakeLists.txt    -> no OIIO image plugin
#   pxr/imaging/hioOpenVDB/CMakeLists.txt        -> no .vdb volume plugin
# PXR_BUILD_OPENIMAGEIO_PLUGIN=ON and PXR_ENABLE_OPENVDB_SUPPORT=ON are still
# passed (they are required to build Blender's own USD and keep the option set
# identical), but in a GL-free build neither file-format plugin is produced.
# Blender's reference GL-free spike has exactly the same content. If a consumer
# ever needs OIIO-backed image loading or .vdb reading without GL, the two
# early returns above are the only place to change.
#
# Also note: hioImageIO (macOS ImageIO backend) is additionally gated on
# PXR_BUILD_IMAGEIO_PLUGIN, which defaults OFF in this recipe, matching
# Blender's build.
#
# Using the result
# ----------------
# CMake:  set(CMAKE_PREFIX_PATH "$PREFIX;$BLENDER_LIBDIR/tbb;$BLENDER_LIBDIR/imath;$BLENDER_LIBDIR/materialx")
#         find_package(pxr REQUIRED)
#         target_link_libraries(app PRIVATE usd_ms)
#         The installed pxr headers include <tbb/...> and <MaterialX...>
#         directly, so those include dirs must be on the compile path too.
# Runtime: libusd_ms depends only on its Blender siblings (TBB, MaterialX,
#         OpenSubdiv) plus libc/libc++; point the loader at
#         $BLENDER_LIBDIR/{tbb,materialx,opensubdiv}/lib (Linux LD_LIBRARY_PATH,
#         macOS @rpath/DYLD_LIBRARY_PATH).
#
set -euo pipefail

USD_VERSION="26.08"
USD_MD5="333b9530b83bf74036af45d25bdaa4a0"
USD_URI="https://github.com/PixarAnimationStudios/OpenUSD/archive/v${USD_VERSION}.tar.gz"
USD_NAMESPACE="pxrBlender_v$(printf '%s' "$USD_VERSION" | tr '.' '_')"   # pxrBlender_v26_08

# Patches Blender 5.3 applies to USD 26.08, in this exact order.
PATCHES="usd.diff usd_core_profile.diff usd_ctor.diff usd_noboost.diff usd_no_vulkan_sdk.diff usd_storm_vulkan.diff usd_vulkan_headless_3931.diff"

DO_CLEAN=0
DO_VERIFY=1
CONFIGURE_ONLY=0

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
warn() { printf '[%s] warning: %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }

usage() {
  sed -n '2,83p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
}

for arg in "$@"; do
  case "$arg" in
    -c|--clean)          DO_CLEAN=1 ;;
    -n|--no-verify)      DO_VERIFY=0 ;;
    -C|--configure-only) CONFIGURE_ONLY=1 ;;
    -h|--help)           usage ;;
    *)              die "unknown argument: $arg" ;;
  esac
done

# ---------------------------------------------------------------------------
# platform
# ---------------------------------------------------------------------------
case "$(uname -s)" in
  Linux)
    PLATFORM="linux"
    LIB_SUFFIX="linux_x64"
    SHLIB_EXT="so"
    DEFAULT_JOBS=8
    DEFAULT_NICE=19
    ;;
  Darwin)
    PLATFORM="macos"
    LIB_SUFFIX="macos_arm64"
    SHLIB_EXT="dylib"
    DEFAULT_JOBS=10
    DEFAULT_NICE=10
    ;;
  *)
    die "unsupported platform: $(uname -s)"
    ;;
esac

WORKDIR="${WORKDIR:-$HOME/work/no-python/usd-nopy}"
mkdir -p "$WORKDIR"
WORKDIR="$(cd "$WORKDIR" && pwd)"
PREFIX="${PREFIX:-$WORKDIR/install}"
SRC_DIR="$WORKDIR/src"
BUILD_DIR="$WORKDIR/build"
# Drop-in Blender-style libdir next to the build root (not inside it): every
# dependency as a symlink, and `usd` -> our install prefix. That is the root a
# consumer (Baku, Blender's build system) points at instead of lib/<platform>.
OVERLAY="${LIBDIR_OVERLAY:-$(dirname "$WORKDIR")/libdir-$LIB_SUFFIX}"
JOBS="${JOBS:-$DEFAULT_JOBS}"
NICE_LEVEL="${NICE_LEVEL:-$DEFAULT_NICE}"
REPORT="$WORKDIR/build-report.txt"

# ---------------------------------------------------------------------------
# locate Blender's read-only dependency tree
# ---------------------------------------------------------------------------
find_libdir() {
  if [ -n "${BLENDER_LIBDIR:-}" ]; then
    printf '%s\n' "$BLENDER_LIBDIR"
    return
  fi
  for cand in \
      "$HOME/src/blender/lib/$LIB_SUFFIX" \
      "$HOME/work/ba-macos/src/lib-$LIB_SUFFIX" \
      "$HOME/work/fluid-ps/blender/lib/$LIB_SUFFIX" \
      "$HOME/work/freestyle-native/src/blender/lib/$LIB_SUFFIX" \
      "$HOME/work/cycles-native/src/blender/lib/$LIB_SUFFIX"; do
    [ -d "$cand/openimageio" ] && [ -d "$cand/materialx" ] && [ -d "$cand/openvdb" ] && {
      printf '%s\n' "$cand"; return
    }
  done
  die "cannot find Blender's lib/$LIB_SUFFIX (set BLENDER_LIBDIR)"
}

find_patchdir() {
  if [ -n "${PATCHDIR:-}" ]; then
    printf '%s\n' "$PATCHDIR"
    return
  fi
  for cand in \
      "$HOME/src/blender/build_files/build_environment/patches" \
      "$HOME/work/ba-macos/src/blender/build_files/build_environment/patches" \
      "$HOME/work/freestyle-native/src/blender/build_files/build_environment/patches"; do
    [ -f "$cand/usd_noboost.diff" ] && { printf '%s\n' "$cand"; return; }
  done
  printf '' # caller decides
}

BLENDER_LIBDIR="$(find_libdir)"
PATCHDIR="$(find_patchdir)"
[ -n "$PATCHDIR" ] || die "Blender's USD patches not found (set PATCHDIR); \
USD must be built with usd_noboost.diff because no Boost is available in lib/$LIB_SUFFIX"

# ---------------------------------------------------------------------------
# locate the source tarball (never re-download what we already have)
# ---------------------------------------------------------------------------
USD_TARBALL="${USD_TARBALL:-}"
if [ -z "$USD_TARBALL" ]; then
  for cand in "$WORKDIR/usd-v$USD_VERSION.tar.gz" \
              "$HOME/work/no-python/usd-v$USD_VERSION.tar.gz" \
              "$HOME/work/usd-nogl-spike/usd-v$USD_VERSION.tar.gz"; do
    [ -f "$cand" ] && { USD_TARBALL="$cand"; break; }
  done
fi
if [ -z "$USD_TARBALL" ] || [ ! -f "$USD_TARBALL" ]; then
  mkdir -p "$WORKDIR"
  USD_TARBALL="$WORKDIR/usd-v$USD_VERSION.tar.gz"
  log "downloading $USD_URI"
  curl -fL --retry 3 -o "$USD_TARBALL.part" "$USD_URI"
  mv "$USD_TARBALL.part" "$USD_TARBALL"
fi

log "platform       : $PLATFORM ($LIB_SUFFIX)"
log "blender libdir : $BLENDER_LIBDIR"
log "patches        : $PATCHDIR"
log "tarball        : $USD_TARBALL"
log "workdir        : $WORKDIR"
log "prefix         : $PREFIX"
log "jobs / nice    : $JOBS / $NICE_LEVEL"
log "namespace      : $USD_NAMESPACE"
log "libdir overlay : $OVERLAY"

# ---------------------------------------------------------------------------
# 1. overlay dependency dir: every Blender dep as a symlink, `usd` -> our install
# ---------------------------------------------------------------------------
log "step 1/6: overlay libdir $OVERLAY"
mkdir -p "$OVERLAY" 2>/dev/null || mkdir -p "$OVERLAY"
shopt -s nullglob dotglob 2>/dev/null || true
for entry in "$BLENDER_LIBDIR"/*; do
  name="$(basename "$entry")"
  [ "$name" = "usd" ] && continue
  ln -sfn "$entry" "$OVERLAY/$name"
done
shopt -u nullglob dotglob 2>/dev/null || true
[ "$(readlink "$OVERLAY/usd" 2>/dev/null)" = "$PREFIX" ] || ln -sfn "$PREFIX" "$OVERLAY/usd"
mkdir -p "$PREFIX"

# ---------------------------------------------------------------------------
# 2. source tree + Blender patches
# ---------------------------------------------------------------------------
MARKER="$SRC_DIR/.usd-nopy-prepared"
if [ "$DO_CLEAN" -eq 1 ]; then
  log "removing $SRC_DIR and $BUILD_DIR (--clean)"
  rm -rf "$SRC_DIR" "$BUILD_DIR"
fi

if [ -f "$MARKER" ]; then
  log "step 2/6: reusing prepared source tree $SRC_DIR"
else
  log "step 2/6: extracting $USD_TARBALL -> $SRC_DIR"
  rm -rf "$SRC_DIR"
  mkdir -p "$SRC_DIR"
  tar xzf "$USD_TARBALL" -C "$SRC_DIR" --strip-components=1

  for p in $PATCHES; do
    [ -f "$PATCHDIR/$p" ] || die "missing patch: $PATCHDIR/$p"
    log "  patch -p1 < $p"
    if ! patch -p1 -d "$SRC_DIR" --forward --batch < "$PATCHDIR/$p"; then
      if find "$SRC_DIR" -name '*.rej' | head -1 | grep -q .; then
        die "patch $p failed (see .rej in $SRC_DIR)"
      fi
      log "  ($p was already applied)"
    fi
  done

  # The Vulkan patches empty this header instead of deleting it; a stale empty
  # file would shadow the real one. Blender removes it explicitly.
  rm -f "$SRC_DIR/pxr/imaging/hgiVulkan/vk_mem_alloc.h"

  touch "$MARKER"
fi

# ---------------------------------------------------------------------------
# 2b. honour the requested install RPATH
# ---------------------------------------------------------------------------
# USD 26.08's cmake/macros/Private.cmake hardcodes INSTALL_RPATH_USE_LINK_PATH TRUE and
# INSTALL_RPATH "${final}" ($ORIGIN/lib plus the absolute link dirs of MaterialX, OpenSubdiv and
# TBB), overriding the CMAKE_INSTALL_RPATH above. The installed library must search only its own
# $ORIGIN (Linux) / @loader_path (macOS) - exactly what Blender's own prebuilt libusd_ms.so does -
# so the file is patched before configure.
PRIVATE_CMAKE="$SRC_DIR/cmake/macros/Private.cmake"
if [ -f "$PRIVATE_CMAKE" ] && grep -q 'INSTALL_RPATH_USE_LINK_PATH TRUE' "$PRIVATE_CMAKE"; then
  log "step 2b/6: patching $PRIVATE_CMAKE (INSTALL_RPATH is \${CMAKE_INSTALL_RPATH}, no link path)"
  if [ "$(uname -s)" = Darwin ]; then
    SED_INPLACE=(sed -i '')
  else
    SED_INPLACE=(sed -i)
  fi
  "${SED_INPLACE[@]}" \
    -e 's/INSTALL_RPATH_USE_LINK_PATH TRUE/INSTALL_RPATH_USE_LINK_PATH FALSE/' \
    -e 's|INSTALL_RPATH "${final}"|INSTALL_RPATH "${CMAKE_INSTALL_RPATH}"|' "$PRIVATE_CMAKE"
  grep -q 'INSTALL_RPATH_USE_LINK_PATH FALSE' "$PRIVATE_CMAKE" || \
    die "patching $PRIVATE_CMAKE did not take"
fi

# ---------------------------------------------------------------------------
# 3. configure
# ---------------------------------------------------------------------------
CMAKE="${CMAKE:-cmake}"
command -v "$CMAKE" >/dev/null || die "cmake not found (add it to PATH)"
NINJA="${NINJA:-ninja}"
command -v "$NINJA" >/dev/null || die "ninja not found (add it to PATH)"

IMATH_LIB="$BLENDER_LIBDIR/imath/lib/libImath.$SHLIB_EXT"
[ -f "$IMATH_LIB" ] || die "missing $IMATH_LIB"

ARGS=(
  -G Ninja
  -Wno-dev
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_CXX_STANDARD=20
  -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG"
  -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG"
  -DCMAKE_INSTALL_PREFIX="$PREFIX"
  -DBUILD_SHARED_LIBS=ON
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
  -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=OFF
  -DCMAKE_INSTALL_RPATH="$( [ "$(uname -s)" = Darwin ] && printf '%s' '@loader_path' || printf '%s' '$ORIGIN' )"

  # ---- the point of this build -------------------------------------------
  -DPXR_BUILD_MONOLITHIC=ON
  -DPXR_ENABLE_PYTHON_SUPPORT=OFF
  -DPXR_ENABLE_GL_SUPPORT=OFF
  -DPXR_ENABLE_VULKAN_SUPPORT=OFF
  -DPXR_ENABLE_METAL_SUPPORT=OFF

  # ---- ABI: match Blender 5.3's bundled USD ------------------------------
  -DPXR_SET_INTERNAL_NAMESPACE="$USD_NAMESPACE"

  # ---- features we keep ---------------------------------------------------
  -DPXR_ENABLE_MATERIALX_SUPPORT=ON
  -DPXR_ENABLE_OPENVDB_SUPPORT=ON
  -DPXR_BUILD_OPENIMAGEIO_PLUGIN=ON
  -DPXR_BUILD_IMAGING=ON
  -DPXR_BUILD_USD_IMAGING=ON
  -DPXR_BUILD_USD_VALIDATION=ON

  # ---- features we drop ---------------------------------------------------
  -DPXR_BUILD_TESTS=OFF
  -DPXR_BUILD_EXAMPLES=OFF
  -DPXR_BUILD_TUTORIALS=OFF
  -DPXR_BUILD_USDVIEW=OFF
  -DPXR_BUILD_USD_TOOLS=OFF
  -DPXR_BUILD_DOCUMENTATION=OFF
  -DPXR_BUILD_PYTHON_DOCUMENTATION=OFF
  -DPXR_BUILD_ALEMBIC_PLUGIN=OFF
  -DPXR_BUILD_DRACO_PLUGIN=OFF
  -DPXR_BUILD_EMBREE_PLUGIN=OFF
  -DPXR_BUILD_OPENCOLORIO_PLUGIN=OFF
  -DPXR_BUILD_PRMAN_PLUGIN=OFF
  -DPXR_ENABLE_HDF5_SUPPORT=OFF
  -DPXR_ENABLE_OSL_SUPPORT=OFF
  -DPXR_ENABLE_PTEX_SUPPORT=OFF

  # ---- Blender's dependency tree (read only, via the overlay) ------------
  -DOPENSUBDIV_ROOT_DIR="$BLENDER_LIBDIR/opensubdiv"
  -DOpenSubdiv_ROOT_DIR="$BLENDER_LIBDIR/opensubdiv"
  -DOpenImageIO_ROOT="$BLENDER_LIBDIR/openimageio"
  -DMaterialX_ROOT="$BLENDER_LIBDIR/materialx"
  -DOPENVDB_LOCATION="$BLENDER_LIBDIR/openvdb"
  -DOPENEXR_LIBRARIES="$IMATH_LIB"
  -DOPENEXR_INCLUDE_DIR="$BLENDER_LIBDIR/imath/include"
  -DImath_DIR="$BLENDER_LIBDIR/imath/lib/cmake/Imath"
  -DTBB_DIR="$BLENDER_LIBDIR/tbb/lib/cmake/TBB"
  -DTBB_INCLUDE_DIRS="$BLENDER_LIBDIR/tbb/include"
  -DTBB_LIBRARIES="$BLENDER_LIBDIR/tbb/lib/libtbb.$SHLIB_EXT"
  -DTBB_LIBRARIES_DEBUG="$BLENDER_LIBDIR/tbb/lib/libtbb.$SHLIB_EXT"
  -DTBB_LIBRARIES_RELEASE="$BLENDER_LIBDIR/tbb/lib/libtbb.$SHLIB_EXT"
)

if [ "$PLATFORM" = "macos" ]; then
  ARGS+=(
    -DCMAKE_OSX_ARCHITECTURES=arm64
    -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0
  )
fi

log "step 3/6: cmake configure"
mkdir -p "$BUILD_DIR"
log "  cmake ${ARGS[*]} -S $SRC_DIR -B $BUILD_DIR"
nice -n "$NICE_LEVEL" "$CMAKE" "${ARGS[@]}" -S "$SRC_DIR" -B "$BUILD_DIR"

if [ "$CONFIGURE_ONLY" -eq 1 ]; then
  log "--configure-only: stopping after configure"
  exit 0
fi

# ---------------------------------------------------------------------------
# 4. build
# ---------------------------------------------------------------------------
log "step 4/6: build (-j$JOBS, nice -n $NICE_LEVEL)"
START=$(date +%s)
nice -n "$NICE_LEVEL" "$CMAKE" --build "$BUILD_DIR" --parallel "$JOBS"
BUILD_SECONDS=$(( $(date +%s) - START ))
log "build finished in ${BUILD_SECONDS}s"

# ---------------------------------------------------------------------------
# 5. install
# ---------------------------------------------------------------------------
log "step 5/6: install -> $PREFIX"
nice -n "$NICE_LEVEL" "$CMAKE" --install "$BUILD_DIR"

# ---------------------------------------------------------------------------
# 6. verify: no Python, no GL, no X11, no Vulkan
# ---------------------------------------------------------------------------
LIB="$PREFIX/lib/libusd_ms.$SHLIB_EXT"
[ -f "$LIB" ] || die "expected $LIB was not installed"

if [ "$PLATFORM" = "linux" ]; then
  DEPS="$(ldd "$LIB")"
  BANNED_RE='libX11|libGL|libvulkan|libpython|libboost_python'
  UNDEF="$(nm -D -u "$LIB" | grep -E 'Py_|PyObject|_ZN5boost6python|boost::python' || true)"
  DEPS_CMD="ldd"
  UNDEF_CMD="nm -D -u"
  RUNPATH="$(readelf -d "$LIB" | sed -n 's/.*\(RUNPATH\|RPATH\).*\[\(.*\)\].*/\2/p')"
else
  DEPS="$(otool -L "$LIB")"
  BANNED_RE='OpenGL|X11|libpython|libboost_python|libpython3'
  UNDEF="$(nm -u "$LIB" | grep -E 'Py_|PyObject|_ZN5boost6python|boost::python' || true)"
  DEPS_CMD="otool -L"
  UNDEF_CMD="nm -u"
  RUNPATH="$(otool -l "$LIB" | sed -n 's/^ *path \(.*\) (offset [0-9]*)$/\1/p' | paste -sd: -)"
fi
BANNED="$(printf '%s\n' "$DEPS" | grep -E "$BANNED_RE" || true)"
BANNED_COUNT="$(printf '%s' "$BANNED" | grep -c . || true)"
UNDEF_COUNT="$(printf '%s' "$UNDEF" | grep -c . || true)"
DEPS_COUNT="$(printf '%s\n' "$DEPS" | grep -c . || true)"

PLUGINS="$(find "$PREFIX/lib/usd" -name plugInfo.json 2>/dev/null | wc -l | tr -d ' ')"
HEADERS="$(find "$PREFIX/include/pxr" -name '*.h' 2>/dev/null | wc -l | tr -d ' ')"
SIZE_BYTES="$(wc -c < "$LIB" | tr -d ' ')"
SIZE_HUMAN="$(du -h "$LIB" | cut -f1)"

{
  printf 'OpenUSD %s - Python-free / GL-free / X11-free / Vulkan-free\n' "$USD_VERSION"
  printf 'platform        : %s (%s)\n' "$PLATFORM" "$(uname -m)"
  printf 'library         : %s\n' "$LIB"
  printf 'size            : %s bytes (%s)\n' "$SIZE_BYTES" "$SIZE_HUMAN"
  printf 'namespace       : %s\n' "$USD_NAMESPACE"
  printf 'build seconds   : %s\n' "$BUILD_SECONDS"
  printf 'jobs / nice     : %s / %s\n' "$JOBS" "$NICE_LEVEL"
  printf 'link deps       : %s entries (%s)\n' "$DEPS_COUNT" "$DEPS_CMD"
  printf 'runpath         : %s\n' "${RUNPATH:-<none>}"
  printf 'banned deps     : %s (X11/GL/vulkan/python/boost_python)\n' "$BANNED_COUNT"
  printf 'undefined py sym: %s (%s)\n' "$UNDEF_COUNT" "$UNDEF_CMD"
  printf 'plugin descr.   : %s plugInfo.json under lib/usd\n' "$PLUGINS"
  printf 'headers         : %s headers under include/pxr\n' "$HEADERS"
  printf 'source tarball  : %s\n' "$USD_TARBALL"
  printf 'blender libdir  : %s\n' "$BLENDER_LIBDIR"
  printf 'patches         : %s\n' "$PATCHDIR"
  printf 'patched with    : %s\n' "$(printf '%s' "$PATCHES")"
  printf 'cmake           : %s %s\n' "$("$CMAKE" --version | head -1)" "${ARGS[*]}"
} > "$REPORT"

cat "$REPORT"

if [ -n "$BANNED" ]; then
  warn "banned dependencies found:"; printf '%s\n' "$BANNED" >&2
fi
if [ -n "$UNDEF" ]; then
  warn "undefined Python/boost::python symbols found:"; printf '%s\n' "$UNDEF" >&2
fi

STATUS=0
[ "$BANNED_COUNT" -eq 0 ] || { warn "FAIL: $BANNED_COUNT banned link dependencies"; STATUS=1; }
[ "$UNDEF_COUNT" -eq 0 ]  || { warn "FAIL: $UNDEF_COUNT undefined Python symbols"; STATUS=1; }
[ "$PLUGINS" -gt 0 ]      || { warn "FAIL: no plugin descriptors in $PREFIX/lib/usd"; STATUS=1; }
[ "$HEADERS" -gt 0 ]      || { warn "FAIL: no headers in $PREFIX/include/pxr"; STATUS=1; }
case "$PLATFORM:$RUNPATH" in
  linux:'$ORIGIN') ;;
  macos:@loader_path) ;;
  *) warn "FAIL: the library's RUNPATH is '${RUNPATH:-<none>}', not $([ "$PLATFORM" = Darwin ] && printf '%s' @loader_path || printf '%s' '$ORIGIN')"; STATUS=1 ;;
esac

if [ "$STATUS" -eq 0 ]; then
  log "step 6/6: verification passed - 0 banned deps, 0 Python symbols"
elif [ "$DO_VERIFY" -eq 1 ]; then
  die "verification failed"
else
  warn "verification failed (ignored: --no-verify)"
fi

log "done: report written to $REPORT"