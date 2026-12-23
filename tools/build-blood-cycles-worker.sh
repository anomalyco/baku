#!/usr/bin/env bash
# Build the side-by-side Blood Cycles worker (`ba-blood-cycles-worker`) using
# pure Blood (0.0.19+, `make worker`, zero Python) and stage it to the requested
# output path (for example `<prefix>/lib/cycles/ba-blood-cycles-worker`).
#
# usage: tools/build-blood-cycles-worker.sh [--out PATH] [--gpu cpu|cuda|optix|metal]
#                                           [--dir DIR] [--repo URL] [--ref REF]
#                                           [--blood PATH]
#
# Environment overrides:
#   BA_BLOOD_CYCLES_WORKER_OUT  Destination file or directory (default:
#                               build/ba-blood-cycles-worker/ba-blood-cycles-worker)
#   BLOOD_CYCLES_DIR            Existing local blood-cycles checkout (skips cloning)
#   BLOOD_CYCLES_REPO           Git repository URL (default:
#                               https://github.com/anomalyco/blood-cycles.git)
#   BLOOD_CYCLES_REF            Git ref (branch, tag, or commit SHA; default: main)
#   BLOOD_CYCLES_TOKEN          Optional GitHub token for private HTTPS clones
#   BLOOD_CYCLES_GPU            Backend: cpu, cuda, optix (alias for cuda), or metal
#   BLOOD                       Path to the Blood compiler executable
#   BLOOD_CYCLES_LTO            Optional LTO flag override passed to `make`
#   CUDA_PTX_ARCH               CUDA PTX arch (default: compute_75 for cuda/optix)
#   CUDA_CUBIN_ARCH             CUDA cubin arch (default: sm_89 for cuda/optix)
#   CUDA_PORTABLE               Portable PTX/cubin mode (default: 1 for cuda/optix)
#   NVRTC_LIB                   Optional explicit libnvrtc.so path for CUDA builds
set -euo pipefail

die() { echo "build-blood-cycles-worker: $*" >&2; exit 1; }

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
out="${BA_BLOOD_CYCLES_WORKER_OUT:-}"
gpu="${BLOOD_CYCLES_GPU:-}"
src_dir="${BLOOD_CYCLES_DIR:-}"
git_repo="${BLOOD_CYCLES_REPO:-https://github.com/anomalyco/blood-cycles.git}"
git_ref="${BLOOD_CYCLES_REF:-main}"
blood="${BLOOD:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out)
      [[ $# -ge 2 ]] || die "--out requires a path"
      out="$2"
      shift 2
      ;;
    --gpu)
      [[ $# -ge 2 ]] || die "--gpu requires a value (cpu|cuda|optix|metal)"
      gpu="$2"
      shift 2
      ;;
    --dir)
      [[ $# -ge 2 ]] || die "--dir requires a directory"
      src_dir="$2"
      shift 2
      ;;
    --repo)
      [[ $# -ge 2 ]] || die "--repo requires a URL"
      git_repo="$2"
      shift 2
      ;;
    --ref)
      [[ $# -ge 2 ]] || die "--ref requires a git ref"
      git_ref="$2"
      shift 2
      ;;
    --blood)
      [[ $# -ge 2 ]] || die "--blood requires an executable path"
      blood="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    -*)
      die "unknown option: $1"
      ;;
    *)
      if [[ -z "$out" ]]; then
        out="$1"
        shift
      else
        die "unexpected argument: $1"
      fi
      ;;
  esac
done

if [[ -z "$out" ]]; then
  out="$repo_root/build/ba-blood-cycles-worker/ba-blood-cycles-worker"
elif [[ -d "$out" || "$out" == */ ]]; then
  out="${out%/}/ba-blood-cycles-worker"
fi

# Resolve the Blood compiler.
if [[ -z "$blood" ]]; then
  if [[ -x "$HOME/.blood/bin/blood" ]]; then
    blood="$HOME/.blood/bin/blood"
  elif [[ -x "$HOME/.local/bin/blood" ]]; then
    blood="$HOME/.local/bin/blood"
  elif command -v blood >/dev/null 2>&1; then
    blood="$(command -v blood)"
  else
    die "blood compiler not found; install Blood 0.0.19+ or set BLOOD=/path/to/blood"
  fi
elif [[ "$blood" != */* ]]; then
  blood="$(command -v "$blood" 2>/dev/null)" || die "BLOOD='$blood' not found on PATH"
fi
[[ -x "$blood" ]] || die "Blood compiler is not executable: $blood"
blood_version="$("$blood" --version 2>&1)" || die "failed to run $blood --version"
echo "build-blood-cycles-worker: using $blood ($blood_version)" >&2

# Detect host and normalize GPU backend.
host_os="$(uname -s)"
host_arch="$(uname -m)"
has_nvrtc() {
  if [[ -n "${NVRTC_LIB:-}" && -f "${NVRTC_LIB}" ]]; then
    return 0
  fi
  local dir
  for dir in /usr/local/cuda/lib64 /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib; do
    if compgen -G "$dir/libnvrtc.so*" >/dev/null 2>&1; then
      return 0
    fi
  done
  return 1
}

if [[ -z "$gpu" ]]; then
  if [[ "$host_os" == Darwin && "$host_arch" == arm64 ]]; then
    gpu="metal"
  elif [[ "$host_os" == Linux ]] && has_nvrtc; then
    gpu="cuda"
  else
    gpu="cpu"
  fi
fi

gpu_lc="$(printf '%s' "$gpu" | tr '[:upper:]' '[:lower:]')"
case "$gpu_lc" in
  optix|cuda)
    [[ "$host_os" == Linux ]] || die "GPU=$gpu is only supported on Linux"
    gpu="cuda"
    ;;
  metal)
    [[ "$host_os" == Darwin && "$host_arch" == arm64 ]] || die "GPU=metal requires macOS arm64"
    gpu="metal"
    ;;
  cpu)
    gpu="cpu"
    ;;
  *)
    die "unsupported GPU backend '$gpu' (expected cpu, cuda, optix, or metal)"
    ;;
esac

tmp_dir=""
cleanup() {
  if [[ -n "$tmp_dir" ]]; then
    rm -rf "$tmp_dir"
  fi
}
trap cleanup EXIT

if [[ -n "$src_dir" ]]; then
  [[ -d "$src_dir" ]] || die "BLOOD_CYCLES_DIR does not exist: $src_dir"
  src_dir="$(cd "$src_dir" && pwd)"
else
  [[ -n "$git_repo" ]] || die "BLOOD_CYCLES_REPO must not be empty"
  [[ -n "$git_ref" ]] || die "BLOOD_CYCLES_REF must not be empty"
  tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/blood-cycles-src.XXXXXXXX")"
  src_dir="$tmp_dir/blood-cycles"
  mkdir -p "$src_dir"
  git -C "$src_dir" init -q
  git -C "$src_dir" remote add origin "$git_repo"
  git_auth=()
  if [[ -n "${BLOOD_CYCLES_TOKEN:-}" && "$git_repo" == https://github.com/* ]]; then
    auth_b64="$(printf 'x-access-token:%s' "$BLOOD_CYCLES_TOKEN" | base64 | tr -d '\r\n')"
    git_auth=(-c "http.https://github.com/.extraheader=AUTHORIZATION: basic $auth_b64")
  fi
  echo "build-blood-cycles-worker: fetching $git_repo @ $git_ref" >&2
  git -C "$src_dir" ${git_auth[@]+"${git_auth[@]}"} fetch --depth 1 origin "$git_ref"
  git -C "$src_dir" checkout --quiet --detach FETCH_HEAD
fi

[[ -f "$src_dir/Makefile" ]] || die "Makefile not found in $src_dir"

make_args=(
  -C "$src_dir"
  "BLOOD=$blood"
  "GPU=$gpu"
)
if [[ -n "${BLOOD_CYCLES_LTO+x}" ]]; then
  make_args+=("LTO=$BLOOD_CYCLES_LTO")
fi
if [[ "$gpu" == cuda ]]; then
  make_args+=(
    "CUDA_PORTABLE=${CUDA_PORTABLE:-1}"
    "CUDA_PTX_ARCH=${CUDA_PTX_ARCH:-compute_75}"
    "CUDA_CUBIN_ARCH=${CUDA_CUBIN_ARCH:-sm_89}"
  )
  if [[ -n "${NVRTC_LIB:-}" ]]; then
    make_args+=("NVRTC_LIB=$NVRTC_LIB")
  fi
fi

echo "build-blood-cycles-worker: building target worker (GPU=$gpu)" >&2
make "${make_args[@]}" worker

built="$src_dir/target/ba-cycles-worker"
if [[ ! -x "$built" ]]; then
  built="$src_dir/target/blood-cycles"
fi
[[ -x "$built" ]] || die "build succeeded but worker binary was not produced under $src_dir/target"

out_dir="$(dirname "$out")"
mkdir -p "$out_dir"
out_abs="$(cd "$out_dir" && pwd)/$(basename "$out")"
staged_tmp="$out_abs.tmp.$$"
cp "$built" "$staged_tmp"
chmod 0755 "$staged_tmp"
mv -f "$staged_tmp" "$out_abs"

# Clean-environment smoke check proving the staged binary runs standalone.
version_out="$(env -i PATH=/usr/bin:/bin "$out_abs" --version --features 2>&1)" || {
  echo "build-blood-cycles-worker: staged binary failed --version --features: $version_out" >&2
  exit 1
}
echo "build-blood-cycles-worker: verified $out_abs ($version_out)" >&2
printf '%s\n' "$out_abs"
