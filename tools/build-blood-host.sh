#!/usr/bin/env bash
# Build the pure-Blood shared engine library `libba_ffi.{so,dylib}` (from
# blood/ba-ffi) and the pure-Blood `ba` and `ba-daemon` binaries, staging a
# self-contained layout under `dist/blood-host/`.
#
# Usage: tools/build-blood-host.sh [--strip] [--out DIR] [--blood PATH]
#                                  [--cloud-mock] [--skip-lib] [--skip-blood]
#                                  [--dev]
#
# Environment overrides:
#   BLOOD / BA_BLOOD_BIN  Path to the Blood compiler executable
#   BLOOD_OFFLINE=1       Skip pkg fetch and pass --frozen to blood build
#   BLOOD_FROZEN=1        Pass --frozen to blood build
#   BAKU_NO_STAMP=1       Do not temporarily stamp blood/ba-spec/build_meta.blood
#   BAKU_VERSION          Version string embedded in the build identity
set -euo pipefail

die() { echo "build-blood-host: $*" >&2; exit 1; }

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
out_dir="$repo_root/dist/blood-host"
blood_bin="${BLOOD:-${BA_BLOOD_BIN:-}}"
do_strip=0
skip_lib=0
skip_blood=0
cloud_mock=0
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
    --cloud-mock)
      cloud_mock=1
      shift
      ;;
    --skip-lib)
      skip_lib=1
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
    dst_lib_name="libba_ffi.so"
    ;;
  Darwin)
    os="macos"
    dst_lib_name="libba_ffi.dylib"
    export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-15.0}"
    ;;
  *)
    die "unsupported OS: $(uname -s)"
    ;;
esac

# Build identity is computed under the build lock (see refresh_build_commit),
# before any temporary stamp is written, so overlapping builds never observe
# each other's stamped files as -dirty.
package_version() {
  local v
  v="$(sed -nE 's/^[[:space:]]*version[[:space:]]*[:=][[:space:]]*"([^"]*)".*/\1/p' "$repo_root/blood/ba/package.blood" 2>/dev/null | head -n 1)"
  printf '%s' "${v:-0.7.5}"
}

build_version="$(printf '%s' "${BAKU_VERSION:-}" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
[[ -n "$build_version" ]] || build_version="$(package_version)"
build_commit="unknown"
build_commit_time=""
# The dirty-tree check runs under the build lock (refresh_build_commit) so a
# concurrent build's temporary build_meta.blood/cloud_mock.blood stamp is never
# observed as -dirty. The non-dirty identity is computed up front.
if git -C "$repo_root" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  short_hash="$(git -C "$repo_root" rev-parse --short=7 HEAD 2>/dev/null || true)"
  if [[ -n "$short_hash" ]]; then
    build_commit="${short_hash}"
    build_commit_time="$(git -C "$repo_root" show -s --format=%ct HEAD 2>/dev/null || true)"
  fi
fi
build_date="$(date -u +%Y-%m-%d)"
farm_commit="$(git -C "$repo_root" rev-parse HEAD 2>/dev/null || true)"
[[ -n "$farm_commit" ]] || farm_commit="unknown"

refresh_build_commit() {
  if git -C "$repo_root" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    local short_hash status_out
    short_hash="$(git -C "$repo_root" rev-parse --short=7 HEAD 2>/dev/null || true)"
    if [[ -n "$short_hash" ]]; then
      status_out="$(git -C "$repo_root" --no-optional-locks status --porcelain --untracked-files=no 2>/dev/null || true)"
      if [[ -n "$status_out" ]]; then
        build_commit="${short_hash}-dirty"
      else
        build_commit="${short_hash}"
      fi
      build_commit_time="$(git -C "$repo_root" show -s --format=%ct HEAD 2>/dev/null || true)"
    fi
  fi
}

cc_wrap_dir=""
stage_dir=""
build_lock_owned=0
mock_marker='BAKU_FARM_MOCK_HTTP'
build_meta_file="$repo_root/blood/ba-spec/build_meta.blood"
build_meta_backup=""
cloud_mock_file="$repo_root/blood/ba-farm/cloud_mock.blood"
cloud_mock_backup=""
cleanup() {
  if [[ -n "${build_meta_backup:-}" ]]; then
    if [[ -f "$build_meta_backup" ]]; then
      cp -f "$build_meta_backup" "$build_meta_file"
    fi
    rm -f "$build_meta_backup" "${build_meta_backup}.new"
    build_meta_backup=""
  fi
  if [[ -n "${cloud_mock_backup:-}" ]]; then
    if [[ -f "$cloud_mock_backup" ]]; then
      cp -f "$cloud_mock_backup" "$cloud_mock_file"
    fi
    rm -f "$cloud_mock_backup"
    cloud_mock_backup=""
  fi
  if [[ -n "${cc_wrap_dir:-}" ]]; then
    rm -rf "$cc_wrap_dir"
  fi
  if [[ -n "${stage_dir:-}" ]]; then
    rm -rf "$stage_dir"
    stage_dir=""
  fi
  if [[ "${build_lock_owned:-0}" -eq 1 ]]; then
    exec 9>&- 2>/dev/null || true
    build_lock_owned=0
  fi
}
trap cleanup EXIT INT TERM
trap 'exit 130' INT
trap 'exit 143' TERM

blood_quote() {
  printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g'
}

build_lock_root() {
  if [[ -d "$repo_root/.git" ]]; then
    printf '%s' "$repo_root/.git"
    return 0
  fi
  local git_dir
  git_dir="$(git -C "$repo_root" rev-parse --absolute-git-dir 2>/dev/null || true)"
  if [[ -n "$git_dir" && -d "$git_dir" ]]; then
    printf '%s' "$git_dir"
    return 0
  fi
  printf '%s' "${TMPDIR:-/tmp}"
}

acquire_build_lock() {
  local root lock_path
  root="$(build_lock_root)"
  lock_path="$root/baku-blood-host-build.lock"
  # Kernel-managed advisory lock held on bash fd 9 for the life of this process.
  # The lock file is never unlinked: unlinking would break flock mutual exclusion
  # between a holder and a waiter that opened the old path.
  exec 9>>"$lock_path"
  if command -v flock >/dev/null 2>&1; then
    echo "[build-blood-host] waiting for build lock: $lock_path" >&2
    flock 9
  elif command -v perl >/dev/null 2>&1; then
    echo "[build-blood-host] waiting for build lock: $lock_path" >&2
    perl -MFcntl=:flock -e 'open(my $fh, ">&=", 9) or exit 1; flock($fh, LOCK_EX) or exit 1;'
  elif command -v python3 >/dev/null 2>&1; then
    echo "[build-blood-host] waiting for build lock: $lock_path" >&2
    python3 -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX)'
  else
    die "no flock, perl, or python3 available for build lock"
  fi
  build_lock_owned=1
}

assert_cloud_mock_clean() {
  if [[ -f "$cloud_mock_file" ]] && LC_ALL=C grep -aq "$mock_marker" "$cloud_mock_file"; then
    die "$cloud_mock_file already contains $mock_marker (left behind by an interrupted --cloud-mock build); restore blood/ba-farm/cloud_mock.blood before building"
  fi
}

stamp_build_meta() {
  [[ -f "$build_meta_file" ]] || die "missing $build_meta_file"
  if [[ "${BAKU_NO_STAMP:-}" == "1" ]]; then
    return 0
  fi
  local ver_q commit_q date_q time_q farm_q line tmp_file
  ver_q="$(blood_quote "$build_version")"
  commit_q="$(blood_quote "$build_commit")"
  date_q="$(blood_quote "$build_date")"
  time_q="$(blood_quote "$build_commit_time")"
  farm_q="$(blood_quote "$farm_commit")"
  build_meta_backup="$(mktemp "${TMPDIR:-/tmp}/baku-build-meta.XXXXXX")"
  cp -f "$build_meta_file" "$build_meta_backup"
  tmp_file="${build_meta_backup}.new"
  while IFS= read -r line || [[ -n "$line" ]]; do
    case "$line" in
      'pub const BUILD_VERSION: str = '*)
        printf 'pub const BUILD_VERSION: str = "%s"\n' "$ver_q"
        ;;
      'pub const BUILD_COMMIT: str = '*)
        printf 'pub const BUILD_COMMIT: str = "%s"\n' "$commit_q"
        ;;
      'pub const BUILD_DATE: str = '*)
        printf 'pub const BUILD_DATE: str = "%s"\n' "$date_q"
        ;;
      'pub const BUILD_COMMIT_TIME: str = '*)
        printf 'pub const BUILD_COMMIT_TIME: str = "%s"\n' "$time_q"
        ;;
      'pub const FARM_COMMIT: str = '*)
        printf 'pub const FARM_COMMIT: str = "%s"\n' "$farm_q"
        ;;
      *)
        printf '%s\n' "$line"
        ;;
    esac
  done < "$build_meta_file" > "$tmp_file"
  cat "$tmp_file" > "$build_meta_file"
  rm -f "$tmp_file"
}

resolve_blood() {
  local pinned cand
  if [[ -n "$blood_bin" ]]; then
    return 0
  fi
  pinned="$(sed -n 's/^version = "\(.*\)"/\1/p' "$repo_root/tools/blood-toolchain.toml" 2>/dev/null | head -n 1)"
  pinned="${pinned:-0.0.30}"
  if [[ -x "$HOME/.local/share/blood-$pinned/blood" ]]; then
    blood_bin="$HOME/.local/share/blood-$pinned/blood"
  elif [[ -x "$HOME/.blood/toolchains/v$pinned/blood" ]]; then
    blood_bin="$HOME/.blood/toolchains/v$pinned/blood"
  elif [[ -x /opt/blood/blood ]]; then
    blood_bin="/opt/blood/blood"
  elif [[ -n "${RUNNER_TEMP:-}" && -x "$RUNNER_TEMP/blood/blood" ]]; then
    blood_bin="$RUNNER_TEMP/blood/blood"
  elif command -v blood >/dev/null 2>&1; then
    blood_bin="$(command -v blood)"
  else
    die "blood compiler not found (set BLOOD or pass --blood PATH)"
  fi
  [[ -x "$blood_bin" ]] || die "blood compiler is not executable: $blood_bin"
}

setup_cc_wrapper() {
  [[ "$os" == "linux" ]] || return 0
  local real_cc="${BLOOD_CC:-}" cand
  if [[ -z "$real_cc" && "$blood_mode" == "--dev" ]]; then
    real_cc="${BLOOD_DEV_CC:-}"
  fi
  if [[ -z "$real_cc" ]]; then
    for cand in clang clang-21 clang-20 clang-19 clang-18 clang-17 clang-16; do
      if command -v "$cand" >/dev/null 2>&1; then
        real_cc="$(command -v "$cand")"
        break
      fi
    done
  fi
  [[ -n "$real_cc" ]] || die "no clang compiler found for the BLOOD_CC wrapper"
  # Blood 0.0.30 rejects $ORIGIN in package.blood ld_flags. Inject the relative
  # RPATH/SONAME at link time so staged binaries resolve libba_ffi from any
  # working directory without LD_LIBRARY_PATH and without post-strip ELF edits.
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
  if [[ "$blood_mode" == "--dev" ]]; then
    export BLOOD_DEV_CC="$cc_wrap_dir/cc"
  fi
}

mkdir -p "$out_dir/bin" "$out_dir/lib" "$out_dir/include" "$out_dir/bindings"
out_dir="$(cd "$out_dir" && pwd)"
dst_lib="$out_dir/lib/$dst_lib_name"
work_lib="$dst_lib"
work_ba="$out_dir/bin/ba"
work_daemon="$out_dir/bin/ba-daemon"

# Stage bindings/blood next to bin/ and lib/ so <exe>/../bindings/blood resolves.
ln -sfn "$repo_root/bindings/blood" "$out_dir/bindings/blood"
cp -f "$repo_root/blood/ba-ffi/include/baku.h" "$out_dir/include/baku.h"

need_blood=0
if [[ "$skip_lib" -eq 0 || "$skip_blood" -eq 0 ]]; then
  need_blood=1
fi

if [[ "$need_blood" -eq 1 ]]; then
  resolve_blood
  setup_cc_wrapper

  if [[ -f "$repo_root/package.lock" && "${BLOOD_OFFLINE:-}" != "1" && "${BLOOD_OFFLINE:-}" != "true" ]]; then
    echo "[build-blood-host] fetching locked Blood packages"
    (
      cd "$repo_root"
      "$blood_bin" --no-color pkg fetch
    ) || die "blood pkg fetch failed"
  fi

  # Hold the lock from the first temporary stamping until the exit trap has
  # restored build_meta.blood and cloud_mock.blood, so overlapping stock and
  # --cloud-mock builds cannot see or leave each other's stamped files.
  acquire_build_lock
  refresh_build_commit
  assert_cloud_mock_clean

  stamp_build_meta

  blood_args=(--no-color)
  if [[ "${BLOOD_OFFLINE:-}" == "1" || "${BLOOD_OFFLINE:-}" == "true" || "${BLOOD_FROZEN:-}" == "1" ]]; then
    blood_args+=(--frozen)
  fi

  stage_dir="$out_dir/.stage-$$"
  rm -rf "$stage_dir"
  mkdir -p "$stage_dir/bin" "$stage_dir/lib"

  export LIBRARY_PATH="$stage_dir/lib:$out_dir/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"

  if [[ "$skip_lib" -eq 0 ]]; then
    work_lib="$stage_dir/lib/$dst_lib_name"
    echo "[build-blood-host] building blood/ba-ffi -> $dst_lib"
    (
      cd "$repo_root"
      BAKU_LINK_SONAME=libba_ffi.so "$blood_bin" "${blood_args[@]}" build blood/ba-ffi --emit cdylib "$blood_mode" -o "$work_lib"
    )
    [[ -f "$work_lib" ]] || die "missing built library: $dst_lib"
    if [[ "$os" == "macos" ]]; then
      if command -v install_name_tool >/dev/null 2>&1; then
        install_name_tool -id "@rpath/$dst_lib_name" "$work_lib"
      fi
      codesign --force --sign - "$work_lib"
    fi
  else
    [[ -f "$dst_lib" ]] || die "missing staged library: $dst_lib (--skip-lib)"
  fi

  if [[ "$skip_blood" -eq 0 ]]; then
    work_ba="$stage_dir/bin/ba"
    work_daemon="$stage_dir/bin/ba-daemon"
    ba_entry="ba_cli.main"
    daemon_entry="ba_daemon.main"
    if [[ "$cloud_mock" -eq 1 ]]; then
      [[ -f "$cloud_mock_file" ]] || die "missing $cloud_mock_file"
      cloud_mock_backup="$(mktemp "${TMPDIR:-/tmp}/baku-cloud-mock.XXXXXX")"
      cp -f "$cloud_mock_file" "$cloud_mock_backup"
      cat > "$cloud_mock_file" <<'CMEOF'
// SPDX-License-Identifier: MIT
// Temporarily stamped by tools/build-blood-host.sh --cloud-mock (restored on exit).
namespace ba_farm

pub fn cloud_mock_env_read() -> Option<(str, str)> needs { std.sys.Env, CloudMock } {
    let name = "BAKU_FARM_MOCK_HTTP"
    match std.sys.Env.var(name) {
        .Some(v) => .Some((name.clone(), v)),
        .None => CloudMock.env(),
    }
}
CMEOF
    fi

    echo "[build-blood-host] building $ba_entry -> $out_dir/bin/ba"
    (
      cd "$repo_root"
      "$blood_bin" "${blood_args[@]}" build "$ba_entry" "$blood_mode" -o "$work_ba"
    )

    echo "[build-blood-host] building $daemon_entry -> $out_dir/bin/ba-daemon"
    (
      cd "$repo_root"
      "$blood_bin" "${blood_args[@]}" build "$daemon_entry" "$blood_mode" -o "$work_daemon"
    )

    if [[ "$os" == "macos" ]]; then
      for bin in "$work_ba" "$work_daemon"; do
        if command -v install_name_tool >/dev/null 2>&1; then
          install_name_tool -add_rpath "@executable_path/../lib" "$bin" 2>/dev/null || true
        fi
        codesign --force --sign - "$bin"
      done
    fi
  fi
fi

# Fail closed: a stock build must never carry the cloud-mock loopback marker,
# and a cloud-mock build must actually carry it in ba and ba-daemon.
if [[ "$cloud_mock" -eq 1 ]]; then
  mock_targets=()
  if [[ "$skip_blood" -eq 0 ]]; then
    mock_targets+=("$work_ba" "$work_daemon")
  else
    for candidate in "$out_dir/bin/ba" "$out_dir/bin/ba-daemon"; do
      [[ -f "$candidate" ]] && mock_targets+=("$candidate")
    done
  fi
  for f in "${mock_targets[@]+"${mock_targets[@]}"}"; do
    [[ -f "$f" ]] || die "missing cloud-mock artifact: $f"
    LC_ALL=C grep -aq "$mock_marker" "$f" || die "cloud-mock artifact is missing $mock_marker: $f"
  done
else
  stock_targets=("$work_lib")
  if [[ "$skip_blood" -eq 0 ]]; then
    stock_targets+=("$work_ba" "$work_daemon")
  else
    for candidate in "$out_dir/bin/ba" "$out_dir/bin/ba-daemon"; do
      [[ -f "$candidate" ]] && stock_targets+=("$candidate")
    done
  fi
  for f in "${stock_targets[@]}"; do
    [[ -f "$f" ]] || die "missing staged artifact for self-check: $f"
    if LC_ALL=C grep -aq "$mock_marker" "$f"; then
      die "stock build artifact contains $mock_marker: $f"
    fi
  done
fi

if [[ "$do_strip" -eq 1 ]]; then
  echo "[build-blood-host] stripping staged artifacts"
  if [[ "$os" == "linux" ]]; then
    strip --strip-unneeded "$work_lib"
    # Only strip freshly built Blood binaries so --skip-blood --strip never runs
    # GNU strip on a binary already rewritten by patchelf.
    if [[ "$skip_blood" -eq 0 ]]; then
      for bin in "$work_ba" "$work_daemon"; do
        if [[ -f "$bin" ]]; then
          strip "$bin"
        fi
      done
    fi
  else
    strip -x "$work_lib"
    codesign --force --sign - "$work_lib"
    for bin in "$work_ba" "$work_daemon"; do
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
  for bin in "$work_ba" "$work_daemon"; do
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

# Only verified, stripped artifacts are installed at the final output paths.
if [[ "$need_blood" -eq 1 ]]; then
  if [[ "$skip_lib" -eq 0 ]]; then
    mv -f "$work_lib" "$dst_lib"
  fi
  if [[ "$skip_blood" -eq 0 ]]; then
    mv -f "$work_ba" "$out_dir/bin/ba"
    mv -f "$work_daemon" "$out_dir/bin/ba-daemon"
  fi
fi

if [[ "$os" == "linux" && "$skip_blood" -eq 0 ]]; then
  if [[ -d "$out_dir/bin/lib" && ! -L "$out_dir/bin/lib" ]]; then
    rm -rf "$out_dir/bin/lib"
  fi
  ln -sfn ../lib "$out_dir/bin/lib"
  [[ -f "$out_dir/bin/lib/$dst_lib_name" ]] || die "broken symlink: $out_dir/bin/lib -> ../lib"
fi

echo "[build-blood-host] staged in $out_dir"
if [[ -f "$dst_lib" ]]; then
  ls -lh "$dst_lib"
fi
for bin in "$out_dir/bin/ba" "$out_dir/bin/ba-daemon"; do
  if [[ -f "$bin" ]]; then
    ls -lh "$bin"
  fi
done
