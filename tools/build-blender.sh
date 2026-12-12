#!/usr/bin/env bash
# Reproducible build recipe for the Baku library (Blender 5.3.0 library + C ABI shim):
# libbaku.so on Linux, libbaku.dylib on macOS.
#
# Builds stock Blender v5.3.0 (commit 02f0899d78e3) as a shared library with:
# - WITH_BAKU_LIB=ON (exports ba_* C ABI symbols)
# - WITH_PYTHON=OFF: no CPython in the package. Scene scripts run in the confined Psychoscript VM
#   (script.run), the operators and exporters Blender writes in Python are native crates (bl_ops,
#   glTF, FBX, Cycles registration, Mantaflow, Freestyle style modules), and USD is the
#   Python/GL/X11-free OpenUSD 26.08 under BLENDER_LIBDIR.
# - USD, Alembic, OpenVDB, OpenSubdiv, OIDN, MaterialX, Fluid/Bullet/Jolt all ON.
# - WITH_HEADLESS=ON (no windowing system, no audio; GHOST's headless system gives the offscreen
#   GPU context, so Blender initialises on any thread and outside a GUI session)
# - WITH_CODEC_FFMPEG=ON, WITH_AUDASPACE=ON, WITH_CODEC_SNDFILE=ON (movie files with their sound, as
#   stock: the headless preset turns them off; the precompiled libs are static, so nothing is
#   installed beside the library). No audio device: sound is only mixed down into movies.
# Linux: EEVEE on Vulkan, Cycles CUDA + OptiX. macOS: EEVEE and Cycles on Metal.
#
# Measured clean build time on 32-core Linux (28 Ninja jobs + ld.lld): ~6m 27s.
#
# Overrides: BLENDER_DIR (source tree, e.g. a git worktree), BLENDER_BUILD_DIR, BLENDER_LIBDIR
# (precompiled libs, to share one checkout between trees), CCACHE (compiler launcher),
# BAKU_PATCH (the patch file the source tree carries, default patches/blender-5.3-ba-lib.patch: applied
# when the tree lacks the shim, and its sha256 built into the library, which ba_lib_patch() reports),
# BLENDER_CONFIGURE_ONLY=1 (stop after cmake).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_ROOT="${BLENDER_SRC_ROOT:-$HOME/src}"
BLENDER_DIR="${BLENDER_DIR:-${SRC_ROOT}/blender}"
OPTIX_DIR="${SRC_ROOT}/optix-dev"
BUILD_DIR="${BLENDER_BUILD_DIR:-${SRC_ROOT}/build-baku}"
INSTALL_DIR="${BAKU_LIB_DIR:-$HOME/opt/baku/lib}"
PORTABLE_BLENDER="${PORTABLE_BLENDER_DIR:-$HOME/opt/blender}"
JOBS="${JOBS:-28}"
PATCH_FILE="${BAKU_PATCH:-${REPO_ROOT}/patches/blender-5.3-ba-lib.patch}"
BLENDER_TAG="v5.3.0"
BLENDER_COMMIT="02f0899d78e374b63e7181d9061e1f7ab03419cc"
OPTIX_TAG="v8.1.0"

case "$(uname -s)" in
  Darwin)
    # One SDK for the compiler's default sysroot (which xcrun matches to the running OS, possibly
    # the Command Line Tools') and Blender's CMAKE_OSX_SYSROOT (the active developer dir's).
    export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
    PLATFORM_LIBS="macos_arm64"
    LIB_FILE="libbaku.dylib"
    PLATFORM_ARGS=(
      -DWITH_METAL_BACKEND=ON
      -DWITH_VULKAN_BACKEND=OFF
      -DWITH_CYCLES_DEVICE_METAL=ON
      -DWITH_CYCLES_DEVICE_CUDA=OFF
      -DWITH_CYCLES_DEVICE_OPTIX=OFF
    )
    ;;
  *)
    PLATFORM_LIBS="linux_x64"
    LIB_FILE="libbaku.so"
    PLATFORM_ARGS=(
      -DWITH_VULKAN_BACKEND=ON
      -DWITH_OPENGL_BACKEND=OFF
      -DWITH_CYCLES_DEVICE_CUDA=ON
      -DWITH_CYCLES_DEVICE_OPTIX=ON
      -DWITH_CYCLES_CUDA_BINARIES=OFF
      -DWITH_CUDA_DYNLOAD=ON
      -DOPTIX_ROOT_DIR="${OPTIX_DIR}"
      -DWITH_CYCLES_DEVICE_METAL=OFF
      -DWITH_GHOST_WAYLAND=OFF
      -DWITH_GHOST_X11=OFF
      -DCMAKE_SHARED_LINKER_FLAGS="-fuse-ld=lld"
      -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld"
    )
    ;;
esac
LIBDIR="${BLENDER_LIBDIR:-${BLENDER_DIR}/lib/${PLATFORM_LIBS}}"

export PATH="$HOME/.local/bin:$PATH"
mkdir -p "${SRC_ROOT}"

if [ ! -e "${BLENDER_DIR}/.git" ]; then
  git clone --depth 1 --branch "${BLENDER_TAG}" https://projects.blender.org/blender/blender.git "${BLENDER_DIR}"
fi
ACTUAL_COMMIT="$(git -C "${BLENDER_DIR}" rev-parse HEAD)"
if [ "${ACTUAL_COMMIT}" != "${BLENDER_COMMIT}" ]; then
  echo "WARNING: Blender HEAD is ${ACTUAL_COMMIT}, expected pinned ${BLENDER_COMMIT}" >&2
fi

# The lib dir inside the source tree is cloned once; BLENDER_LIBDIR names a prepared one (a lane's
# overlay, a Python/GL/X11-free OpenUSD) and is used as it is.
if [ -z "${BLENDER_LIBDIR:-}" ] && [ ! -e "${LIBDIR}/.git" ]; then
  git clone --depth 1 --branch blender-v5.3-release "https://projects.blender.org/blender/lib-${PLATFORM_LIBS}.git" "${LIBDIR}"
fi
[ -d "${LIBDIR}" ] || { echo "No lib dir at ${LIBDIR}: set BLENDER_LIBDIR to Blender's precompiled libs" >&2; exit 1; }

# Blender's stock libusd_ms links Python (and X11/GL on Linux). If LIBDIR's USD still carries
# Python or X11/GL, build a Python/GL/X11/Vulkan-free OpenUSD v26.08 overlay via
# tools/build-usd-nopy.sh so WITH_PYTHON=OFF ships zero CPython and zero X11/GL dependencies.
usd_needs_nopy() {
  local usd_lib
  if [ "${PLATFORM_LIBS}" = "macos_arm64" ]; then
    usd_lib="${LIBDIR}/usd/lib/libusd_ms.dylib"
    [ -f "${usd_lib}" ] || return 1
    nm -u "${usd_lib}" 2>/dev/null | grep -qE 'Py_|PyObject|boost.*python' && return 0
    otool -L "${usd_lib}" 2>/dev/null | grep -qiE 'OpenGL|libpython' && return 0
  else
    usd_lib="${LIBDIR}/usd/lib/libusd_ms.so"
    [ -f "${usd_lib}" ] || return 1
    nm -D -u "${usd_lib}" 2>/dev/null | grep -qE 'Py_|PyObject|boost.*python' && return 0
    ldd "${usd_lib}" 2>/dev/null | grep -qE 'libX11|libGL\.|libGLX|libvulkan|libpython' && return 0
  fi
  return 1
}
if usd_needs_nopy; then
  USD_WORKDIR="${BAKU_USD_WORKDIR:-${SRC_ROOT}/usd-nopy-${PLATFORM_LIBS}}"
  USD_OVERLAY="${SRC_ROOT}/libdir-nopy-${PLATFORM_LIBS}"
  WORKDIR="${USD_WORKDIR}" OVERLAY_DIR="${USD_OVERLAY}" BASE_LIBDIR="${LIBDIR}" \
    BLENDER_SRC="${BLENDER_DIR}" JOBS="${JOBS}" bash "${REPO_ROOT}/tools/build-usd-nopy.sh"
  LIBDIR="${USD_OVERLAY}"
fi

EXTRA_ARGS=()
if [ -n "${BLENDER_LIBDIR:-}" ] || [ "${LIBDIR}" != "${BLENDER_DIR}/lib/${PLATFORM_LIBS}" ]; then
  EXTRA_ARGS+=("-DLIBDIR=${LIBDIR}")
fi
if [ -n "${CCACHE:-}" ]; then
  EXTRA_ARGS+=("-DCMAKE_C_COMPILER_LAUNCHER=${CCACHE}" "-DCMAKE_CXX_COMPILER_LAUNCHER=${CCACHE}")
fi

if [ "${PLATFORM_LIBS}" = "linux_x64" ] && [ ! -d "${OPTIX_DIR}/.git" ]; then
  git clone --depth 1 --branch "${OPTIX_TAG}" https://github.com/NVIDIA/optix-dev.git "${OPTIX_DIR}"
fi

# Apply our C ABI shim patch idempotently
[ -f "${PATCH_FILE}" ] || { echo "No patch file ${PATCH_FILE}: set BAKU_PATCH to the patch the source tree carries" >&2; exit 1; }
if [ ! -f "${BLENDER_DIR}/source/creator/ba_shim.h" ]; then
  git -C "${BLENDER_DIR}" apply "${PATCH_FILE}"
fi
if command -v sha256sum > /dev/null; then
  PATCH_SHA256="$(sha256sum "${PATCH_FILE}" | cut -d ' ' -f 1)"
else
  PATCH_SHA256="$(shasum -a 256 "${PATCH_FILE}" | cut -d ' ' -f 1)"
fi

cmake -S "${BLENDER_DIR}" -B "${BUILD_DIR}" -G Ninja \
  -C "${BLENDER_DIR}/build_files/cmake/config/blender_headless.cmake" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
  -DWITH_INSTALL_PORTABLE=ON \
  -DWITH_BAKU_LIB=ON \
  -DBAKU_LIB_PATCH="${PATCH_SHA256}" \
  -DWITH_HEADLESS=ON \
  -DWITH_CODEC_FFMPEG=ON \
  -DWITH_AUDASPACE=ON \
  -DWITH_CODEC_SNDFILE=ON \
  -DWITH_PYTHON=OFF \
  -DWITH_PYTHON_INSTALL=OFF \
  -DWITH_CYCLES=ON \
  -DWITH_MOD_FLUID=ON \
  -DWITH_FREESTYLE=ON \
  -DWITH_USD=ON \
  -DWITH_HYDRA=OFF \
  -DWITH_DRACO=OFF \
  -DWITH_MESHOPTIMIZER=OFF \
  -DWITH_KTX=OFF \
  -DWITH_CYCLES_DEVICE_HIP=OFF \
  -DWITH_CYCLES_DEVICE_ONEAPI=OFF \
  -DWITH_XR_OPENXR=OFF \
  -DWITH_SDL=OFF \
  -DWITH_BLENDER_THUMBNAILER=OFF \
  -DWITH_DOC_MANPAGE=OFF \
  "${PLATFORM_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"

if [ -n "${BLENDER_CONFIGURE_ONLY:-}" ]; then
  exit 0
fi

ninja -C "${BUILD_DIR}" -j "${JOBS}" install

# No CPython ships. WITH_PYTHON=OFF builds Blender without an interpreter: no 5.3/python tree, no
# libpython (static or shared), and no Python source under 5.3/. The build refuses rather than
# ship one, so a changed CMake default cannot put an interpreter back in the package.
no_python() {
  local found
  found="$(find "${INSTALL_DIR}" \( -name 'libpython*' -o -name 'python3*' \) -print -quit)"
  [ -z "${found}" ] || { echo "libpython in the install: ${found}" >&2; exit 1; }
  # OpenUSD's schema-codegen templates are for usdGenSchema, a Python tool this package does not
  # ship: the plugin data the library needs does not include them.
  rm -rf "${INSTALL_DIR}/lib/usd/usd/resources/codegenTemplates"
  # No Python at all: scripts/ and extensions/ are not installed without an interpreter, and the
  # plugin data beside libusd_ms carries none.
  found="$(find "${INSTALL_DIR}" -name '*.py' -print -quit)"
  [ -z "${found}" ] || { echo "Python source in the install: ${found}" >&2; exit 1; }
  [ ! -e "${INSTALL_DIR}/5.3/python" ] || { echo "5.3/python exists: the lib ships an interpreter" >&2; exit 1; }
  # The library itself imports no Python C API symbol and links no libpython.
  case "$(uname -s)" in
    Darwin)
      otool -L "${INSTALL_DIR}/${LIB_FILE}" | grep -qi 'libpython' && { echo "${LIB_FILE} links libpython" >&2; exit 1; }
      nm -gU "${INSTALL_DIR}/${LIB_FILE}" | grep -qE 'Py_Initialize|PyRun_|PyEval_' && { echo "${LIB_FILE} exports the Python C API" >&2; exit 1; } ;;
    *)
      ldd "${INSTALL_DIR}/${LIB_FILE}" | grep -qi 'libpython' && { echo "${LIB_FILE} links libpython" >&2; exit 1; }
      nm -D "${INSTALL_DIR}/${LIB_FILE}" | grep -qE 'Py_Initialize|PyRun_|PyEval_' && { echo "${LIB_FILE} exports the Python C API" >&2; exit 1; } ;;
  esac
  true
}
no_python

# Cycles' precompiled CUDA/OptiX kernels (Linux), from the official Blender 5.3.0 at
# PORTABLE_BLENDER_DIR (tools/fetch-cycles-kernels.sh fetches just them): this build makes none
# (WITH_CYCLES_CUDA_BINARIES=OFF), and without them Cycles has no NVIDIA GPU, so missing ones fail.
if [ "${PLATFORM_LIBS}" = "linux_x64" ]; then
  KERNELS="${PORTABLE_BLENDER}/5.3/scripts/addons_core/cycles/lib"
  for pattern in 'kernel_sm_*.cubin.zst' 'kernel_compute_*.ptx.zst' 'kernel_optix*.ptx.zst'; do
    if ! compgen -G "${KERNELS}/${pattern}" > /dev/null; then
      echo "No Cycles kernels ${pattern} in ${KERNELS}: set PORTABLE_BLENDER_DIR to an official Blender 5.3.0, or run tools/fetch-cycles-kernels.sh <dir> and set it to <dir>" >&2
      exit 1
    fi
  done
  mkdir -p "${INSTALL_DIR}/5.3/scripts/addons_core/cycles/lib"
  cp -f "${KERNELS}"/kernel_sm_*.cubin.zst "${KERNELS}"/kernel_compute_*.ptx.zst "${KERNELS}"/kernel_optix*.ptx.zst \
        "${INSTALL_DIR}/5.3/scripts/addons_core/cycles/lib/"
fi

echo "Installed ${LIB_FILE} -> ${INSTALL_DIR}/${LIB_FILE}"
ls -lh "${INSTALL_DIR}/${LIB_FILE}" "${INSTALL_DIR}/include/ba_shim.h"