#!/usr/bin/env bash
# Build the unified shared engine library `libba_ffi.{so,dylib}` (from
# crates/ba-host-bridge) and the pure-Blood `ba` and `ba-daemon` binaries,
# staging a self-contained layout under `dist/blood-host/`.
#
# Usage: tools/build-blood-host.sh [--strip] [--out DIR] [--blood PATH]
#                                  [--skip-rust] [--skip-blood] [--dev]
#
# Environment overrides:
#   BLOOD / BA_BLOOD_BIN  Path to the Blood compiler executable
#   CARGO_BUILD_JOBS      Parallel Rust build jobs (default: 8)
#   CARGO_TARGET_DIR      Cargo target directory (default: <repo>/target)
#   CARGO_LOCKED=true     Pass --locked to cargo (cargo itself ignores this variable)
set -euo pipefail

die() { echo "build-blood-host: $*" >&2; exit 1; }

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
out_dir="$repo_root/dist/blood-host"
blood_bin="${BLOOD:-${BA_BLOOD_BIN:-}}"
do_strip=0
skip_rust=0
skip_blood=0
blood_mode="--release"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --strip)
      do_strip=1
      shift
      ;;
    --out)
      [[ $# -ge 2 ]] || die "--out requires a directory path"
      out_dir="$2"
      shift 2
      ;;
    --blood)
      [[ $# -ge 2 ]] || die "--blood requires an executable path"
      blood_bin="$2"
      shift 2
      ;;
    --skip-rust)
      skip_rust=1
      shift
      ;;
    --skip-blood)
      skip_blood=1
      shift
      ;;
    --dev)
      blood_mode="--dev"
      shift
      ;;
    -h|--help)
      sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      die "unknown option: $1"
      ;;
  esac
done

case "$(uname -s)" in
  Linux)
    os="linux"
    src_lib_name="libba_host_ffi.so"
    dst_lib_name="libba_ffi.so"
    ;;
  Darwin)
    os="macos"
    src_lib_name="libba_host_ffi.dylib"
    dst_lib_name="libba_ffi.dylib"
    export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-15.0}"
    ;;
  *)
    die "unsupported OS: $(uname -s)"
    ;;
esac

target_dir="${CARGO_TARGET_DIR:-$repo_root/target}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}"

mkdir -p "$out_dir/bin" "$out_dir/lib" "$out_dir/bindings"
out_dir="$(cd "$out_dir" && pwd)"

if [[ "$skip_rust" -eq 0 ]]; then
  echo "[build-blood-host] building ba-host-bridge (release, jobs=$CARGO_BUILD_JOBS)"
  cargo_flags=(--release)
  [[ "${CARGO_LOCKED:-}" == true ]] && cargo_flags+=(--locked)
  cargo build --manifest-path "$repo_root/Cargo.toml" "${cargo_flags[@]}" -p ba-host-bridge
fi

src_lib="$target_dir/release/$src_lib_name"
dst_lib="$out_dir/lib/$dst_lib_name"
[[ -f "$src_lib" ]] || die "missing built library: $src_lib"
cp -f "$src_lib" "$dst_lib"

if [[ "$os" == "macos" ]]; then
  if command -v install_name_tool >/dev/null 2>&1; then
    install_name_tool -id "@rpath/$dst_lib_name" "$dst_lib"
  fi
  codesign --force --sign - "$dst_lib"
fi

# Stage bindings/blood next to bin/ and lib/ so <exe>/../bindings/blood resolves.
ln -sfn "$repo_root/bindings/blood" "$out_dir/bindings/blood"

if [[ "$skip_blood" -eq 0 ]]; then
  if [[ -z "$blood_bin" ]]; then
    if [[ -x "$HOME/.local/share/blood-0.0.23/blood" ]]; then
      blood_bin="$HOME/.local/share/blood-0.0.23/blood"
    elif command -v blood >/dev/null 2>&1; then
      blood_bin="$(command -v blood)"
    elif [[ -x "$HOME/.local/bin/blood" ]]; then
      blood_bin="$HOME/.local/bin/blood"
    else
      die "blood compiler not found (set BLOOD or pass --blood PATH)"
    fi
  fi
  [[ -x "$blood_bin" ]] || die "blood compiler is not executable: $blood_bin"

  export LIBRARY_PATH="$out_dir/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
  blood_args=(--no-color build)

  echo "[build-blood-host] building blood/ba -> $out_dir/bin/ba"
  (
    cd "$repo_root"
    "$blood_bin" "${blood_args[@]}" ba_cli.main "$blood_mode" -o "$out_dir/bin/ba"
  )

  echo "[build-blood-host] building blood/ba-daemon -> $out_dir/bin/ba-daemon"
  (
    cd "$repo_root"
    "$blood_bin" "${blood_args[@]}" ba_daemon.main "$blood_mode" -o "$out_dir/bin/ba-daemon"
  )

  if [[ "$os" == "linux" ]]; then
    # Blood 0.0.23 rejects $ORIGIN in package.blood ld_flags. Provide bin/lib -> ../lib
    # here; patchelf sets $ORIGIN/../lib:$ORIGIN/lib:$ORIGIN below after optional stripping
    # (required by tools/release-build.sh; otherwise callers need LD_LIBRARY_PATH).
    if [[ -d "$out_dir/bin/lib" && ! -L "$out_dir/bin/lib" ]]; then
      rm -rf "$out_dir/bin/lib"
    fi
    ln -sfn ../lib "$out_dir/bin/lib"
    [[ -f "$out_dir/bin/lib/$dst_lib_name" ]] || die "broken symlink: $out_dir/bin/lib -> ../lib"
  elif [[ "$os" == "macos" ]]; then
    for bin in "$out_dir/bin/ba" "$out_dir/bin/ba-daemon"; do
      if command -v install_name_tool >/dev/null 2>&1; then
        install_name_tool -add_rpath "@executable_path/../lib" "$bin" 2>/dev/null || true
      fi
      codesign --force --sign - "$bin"
    done
  fi
fi

if [[ "$do_strip" -eq 1 ]]; then
  echo "[build-blood-host] stripping staged artifacts"
  if [[ "$os" == "linux" ]]; then
    strip --strip-unneeded "$dst_lib"
    # Only strip freshly built Blood binaries so --skip-blood --strip never runs
    # GNU strip on a binary already rewritten by patchelf.
    if [[ "$skip_blood" -eq 0 ]]; then
      for bin in "$out_dir/bin/ba" "$out_dir/bin/ba-daemon"; do
        if [[ -f "$bin" ]]; then
          strip "$bin"
        fi
      done
    fi
  else
    strip -x "$dst_lib"
    codesign --force --sign - "$dst_lib"
    for bin in "$out_dir/bin/ba" "$out_dir/bin/ba-daemon"; do
      if [[ -f "$bin" ]]; then
        strip -x "$bin"
        codesign --force --sign - "$bin"
      fi
    done
  fi
fi

if [[ "$os" == "linux" && "$skip_blood" -eq 0 ]] && command -v patchelf >/dev/null 2>&1; then
  # Run patchelf strictly after strip: patchelf 0.12 (Rocky Linux 8) relocates
  # .dynsym/.dynstr when inserting a new DT_RUNPATH, and running GNU strip
  # afterward warns ("allocated section `.dynsym' not in segment") and corrupts
  # the ELF (SIGSEGV at startup).
  for bin in "$out_dir/bin/ba" "$out_dir/bin/ba-daemon"; do
    # shellcheck disable=SC2016
    patchelf --set-rpath '$ORIGIN/../lib:$ORIGIN/lib:$ORIGIN' "$bin"
  done
fi

echo "[build-blood-host] staged in $out_dir"
ls -lh "$out_dir/lib/$dst_lib_name"
for bin in "$out_dir/bin/ba" "$out_dir/bin/ba-daemon"; do
  if [[ -f "$bin" ]]; then
    ls -lh "$bin"
  fi
done
