#!/usr/bin/env bash
# Build the unified shared engine library `libba_ffi.{so,dylib}` (from
# crates/ba-host-bridge) and the pure-Blood `ba` and `ba-daemon` binaries,
# staging a self-contained layout under `dist/blood-host/`.
#
# Usage: tools/build-blood-host.sh [--strip] [--out DIR] [--blood PATH]
#                                  [--features LIST] [--cloud-mock]
#                                  [--skip-rust] [--skip-blood] [--dev]
#
# Environment overrides:
#   BLOOD / BA_BLOOD_BIN  Path to the Blood compiler executable
#   BAKU_HOST_FEATURES    Extra Cargo features for ba-host-bridge (e.g. test-hooks)
#   CARGO_BUILD_JOBS      Parallel Rust build jobs (default: 8)
#   CARGO_TARGET_DIR      Cargo target directory (default: <repo>/target)
#   CARGO_LOCKED=true     Pass --locked to cargo (cargo itself ignores this variable)
set -euo pipefail

die() { echo "build-blood-host: $*" >&2; exit 1; }

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
out_dir="$repo_root/dist/blood-host"
blood_bin="${BLOOD:-${BA_BLOOD_BIN:-}}"
host_features="${BAKU_HOST_FEATURES:-}"
do_strip=0
skip_rust=0
skip_blood=0
blood_mode="--release"

append_feature() {
  local feat="$1"
  [[ -n "$feat" ]] || return 0
  if [[ -z "$host_features" ]]; then
    host_features="$feat"
  else
    host_features="$host_features,$feat"
  fi
}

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
    --out=*)
      out_dir="${1#*=}"
      shift
      ;;
    --blood)
      [[ $# -ge 2 ]] || die "--blood requires an executable path"
      blood_bin="$2"
      shift 2
      ;;
    --blood=*)
      blood_bin="${1#*=}"
      shift
      ;;
    --features)
      [[ $# -ge 2 ]] || die "--features requires a feature list"
      append_feature "$2"
      shift 2
      ;;
    --features=*)
      append_feature "${1#*=}"
      shift
      ;;
    --cloud-mock)
      append_feature "test-hooks"
      shift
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
      sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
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
    gpu_lib_name="libba_gpu.so"
    ;;
  Darwin)
    os="macos"
    src_lib_name="libba_host_ffi.dylib"
    dst_lib_name="libba_ffi.dylib"
    gpu_lib_name="libba_gpu.dylib"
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
  feat_note=""
  [[ -n "$host_features" ]] && feat_note=", features=$host_features"
  echo "[build-blood-host] building ba-host-bridge (release, jobs=$CARGO_BUILD_JOBS$feat_note)"
  cargo_flags=(--release)
  [[ "${CARGO_LOCKED:-}" == true ]] && cargo_flags+=(--locked)
  [[ -n "$host_features" ]] && cargo_flags+=(--features "$host_features")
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

cc_wrap_dir=""
cleanup() {
  if [[ -n "${cc_wrap_dir:-}" ]]; then
    rm -rf "$cc_wrap_dir"
  fi
}
trap cleanup EXIT

if [[ "$skip_blood" -eq 0 ]]; then
  pinned_blood_ver="$(sed -n 's/^version = "\(.*\)"/\1/p' "$repo_root/tools/blood-toolchain.toml" 2>/dev/null | head -n 1)"
  pinned_blood_ver="${pinned_blood_ver:-0.0.28}"
  if [[ -z "$blood_bin" ]]; then
    if [[ -x "$HOME/.local/share/blood-$pinned_blood_ver/blood" ]]; then
      blood_bin="$HOME/.local/share/blood-$pinned_blood_ver/blood"
    elif [[ -x "$HOME/.blood/toolchains/v$pinned_blood_ver/blood" ]]; then
      blood_bin="$HOME/.blood/toolchains/v$pinned_blood_ver/blood"
    elif command -v blood >/dev/null 2>&1; then
      blood_bin="$(command -v blood)"
    elif [[ -x "$HOME/.local/bin/blood" ]]; then
      blood_bin="$HOME/.local/bin/blood"
    else
      die "blood compiler not found (set BLOOD or pass --blood PATH)"
    fi
  fi
  [[ -x "$blood_bin" ]] || die "blood compiler is not executable: $blood_bin"

  if [[ "$os" == "linux" ]]; then
    real_cc="${BLOOD_CC:-}"
    if [[ -z "$real_cc" && "$blood_mode" == "--dev" ]]; then
      real_cc="${BLOOD_DEV_CC:-}"
    fi
    if [[ -z "$real_cc" ]]; then
      for cand in clang clang-20 clang-19 clang-18 clang-17 clang-16; do
        if command -v "$cand" >/dev/null 2>&1; then
          real_cc="$(command -v "$cand")"
          break
        fi
      done
    fi
    if [[ -n "$real_cc" ]]; then
      # Blood 0.0.28 rejects $ORIGIN in package.blood ld_flags. Inject the
      # relative DT_RUNPATH at link time so staged binaries resolve
      # ../lib/libba_ffi.so from any working directory without requiring
      # patchelf or LD_LIBRARY_PATH, and without post-strip ELF relocation.
      cc_wrap_dir="$(mktemp -d "${TMPDIR:-/tmp}/baku-blood-cc.XXXXXX")"
      cat > "$cc_wrap_dir/cc" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
real_cc="${BAKU_BLOOD_REAL_CC:?}"
has_out=0
non_link=0
for arg in "$@"; do
  case "$arg" in
    -c|-S|-E|-M|-MM|-fsyntax-only|--version|-dumpmachine|-dumpversion|-print-*|-shared)
      non_link=1
      ;;
    -o|-o*)
      has_out=1
      ;;
  esac
done
if [[ "$has_out" -eq 1 && "$non_link" -eq 0 ]]; then
  # shellcheck disable=SC2016
  exec "$real_cc" -Wl,--enable-new-dtags '-Wl,-rpath,$ORIGIN/../lib:$ORIGIN/lib:$ORIGIN' "$@"
fi
exec "$real_cc" "$@"
EOF
      chmod +x "$cc_wrap_dir/cc"
      export BAKU_BLOOD_REAL_CC="$real_cc"
      export BLOOD_CC="$cc_wrap_dir/cc"
      if [[ "$blood_mode" == "--dev" ]]; then
        export BLOOD_DEV_CC="$cc_wrap_dir/cc"
      fi
    fi
  fi

  # Prefetch verified locked package dependencies before building when a lockfile is present.
  if [[ -f "$repo_root/package.lock" && "${BLOOD_OFFLINE:-}" != "1" && "${BLOOD_OFFLINE:-}" != "true" ]]; then
    echo "[build-blood-host] fetching locked Blood packages"
    (
      cd "$repo_root"
      "$blood_bin" --no-color pkg fetch
    ) || die "blood pkg fetch failed"
  fi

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

  echo "[build-blood-host] building blood/ba-gpu -> $out_dir/lib/$gpu_lib_name"
  (
    cd "$repo_root"
    "$blood_bin" "${blood_args[@]}" blood/ba-gpu "$blood_mode" --emit cdylib -o "$out_dir/lib/$gpu_lib_name"
  )

  if [[ "$os" == "linux" ]]; then
    # Keep bin/lib -> ../lib for local layouts; DT_RUNPATH ($ORIGIN/../lib:$ORIGIN/lib:$ORIGIN)
    # is injected at link time above (or via patchelf below after optional stripping).
    if [[ -d "$out_dir/bin/lib" && ! -L "$out_dir/bin/lib" ]]; then
      rm -rf "$out_dir/bin/lib"
    fi
    ln -sfn ../lib "$out_dir/bin/lib"
    [[ -f "$out_dir/bin/lib/$dst_lib_name" ]] || die "broken symlink: $out_dir/bin/lib -> ../lib"
  elif [[ "$os" == "macos" ]]; then
    if command -v install_name_tool >/dev/null 2>&1; then
      install_name_tool -id "@rpath/$gpu_lib_name" "$out_dir/lib/$gpu_lib_name"
    fi
    codesign --force --sign - "$out_dir/lib/$gpu_lib_name"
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
      strip --strip-unneeded "$out_dir/lib/$gpu_lib_name"
      for bin in "$out_dir/bin/ba" "$out_dir/bin/ba-daemon"; do
        if [[ -f "$bin" ]]; then
          strip "$bin"
        fi
      done
    fi
  else
    strip -x "$dst_lib"
    codesign --force --sign - "$dst_lib"
    if [[ "$skip_blood" -eq 0 ]]; then
      strip -x "$out_dir/lib/$gpu_lib_name"
      codesign --force --sign - "$out_dir/lib/$gpu_lib_name"
    fi
    for bin in "$out_dir/bin/ba" "$out_dir/bin/ba-daemon"; do
      if [[ -f "$bin" ]]; then
        strip -x "$bin"
        codesign --force --sign - "$bin"
      fi
    done
  fi
fi

if [[ "$os" == "linux" && "$skip_blood" -eq 0 ]]; then
  # shellcheck disable=SC2016
  want_rpath='$ORIGIN/../lib:$ORIGIN/lib:$ORIGIN'
  for bin in "$out_dir/bin/ba" "$out_dir/bin/ba-daemon"; do
    have_rpath=""
    if command -v readelf >/dev/null 2>&1; then
      have_rpath="$(readelf -d "$bin" 2>/dev/null | sed -n 's/.*(RUNPATH).*\[\(.*\)\]/\1/p' | head -n 1)"
    fi
    if [[ "$have_rpath" != "$want_rpath" ]] && command -v patchelf >/dev/null 2>&1; then
      # Run patchelf strictly after strip: patchelf 0.12 (Rocky Linux 8) relocates
      # .dynsym/.dynstr when inserting a new DT_RUNPATH, and running GNU strip
      # afterward warns ("allocated section `.dynsym' not in segment") and corrupts
      # the ELF (SIGSEGV at startup).
      patchelf --set-rpath "$want_rpath" "$bin"
    fi
  done
fi

echo "[build-blood-host] staged in $out_dir"
ls -lh "$out_dir/lib/$dst_lib_name"
if [[ -f "$out_dir/lib/$gpu_lib_name" ]]; then
  ls -lh "$out_dir/lib/$gpu_lib_name"
fi
for bin in "$out_dir/bin/ba" "$out_dir/bin/ba-daemon"; do
  if [[ -f "$bin" ]]; then
    ls -lh "$bin"
  fi
done
