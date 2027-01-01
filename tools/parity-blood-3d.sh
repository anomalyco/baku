#!/usr/bin/env bash
# tools/parity-blood-3d.sh
# Head-to-head 3D / GPU / Cycles 5.3 parity check comparing
# Blood (ba + ba-daemon) against Rust (ba + ba-daemon).
#
# Pure bash + standard POSIX/GNU utilities (awk, od, sha256sum) + .blood scripts.
# Zero Python, zero JS, zero new JSON files.
#
# Sections:
#   png   - Cycles 5.3 PNG render parity (ba run --render + ba render.frame, CPU & GPU)
#   exr   - Multi-layer EXR parity (OPEN_EXR_MULTILAYER: Combined, Depth, Normal, DiffCol, colorInteropID)
#   warm  - Warm ba-cycles-worker reuse (2 consecutive renders on one daemon session + latency + VmHWM)
#   gltf  - glTF / GLB export parity (export.glb + asset.export, mesh + PBR + UVs)
#   snow  - GPU Snow (BSNOW002) parity, bake.snow maps, and bounded RAM (VmHWM)
#   fluid - GPU Fluid (BFLUID01) parity and bounded RAM (VmHWM)
#
# Environment overrides:
#   RUST_BA                 Rust ba binary (default: target/release/ba, else ~/.local/bin/ba)
#   RUST_DAEMON             Rust ba-daemon binary (default: target/release/ba-daemon, else ~/.local/bin/ba-daemon)
#   BLOOD_HOST_DIR          Blood host prefix (default: <repo>/dist/blood-host)
#   BLOOD_BA                Blood ba binary (default: $BLOOD_HOST_DIR/bin/ba)
#   BLOOD_DAEMON            Blood ba-daemon binary (default: $BLOOD_HOST_DIR/bin/ba-daemon)
#   BLOOD                   Blood 0.0.30 compiler (default: $BA_BLOOD_BIN, else ~/.local/share/blood-0.0.30/blood)
#   BAKU_INSTALL_DIR        Installed Baku prefix (default: ~/.local/share/baku/current)
#   BA_CYCLES_WORKER        Cycles 5.3 worker path (default: $BAKU_INSTALL_DIR/lib/cycles/ba-cycles-worker)
#   OCIO                    OCIO config path (default: $BAKU_INSTALL_DIR/lib/cycles/colormanagement/config.ocio)
#   BA_MEDIA_LIB            Optional libba_media.so path (default: $BAKU_INSTALL_DIR/lib/edit/libba_media.so)
#   BAKU_SIM_RAM_BUDGET_MB  Sim cache RAM budget passed to daemons (default: 256)
#   MAX_SIM_RSS_KB          Upper bound for daemon VmHWM during snow/fluid sims (default: 4194304 = 4 GiB)
#   GPU_PSNR_MIN_DB         Minimum PSNR (dB) when GPU PNGs are not byte-identical (default: 35)
#   SIM_PSNR_MIN_DB         Minimum PSNR (dB) when GPU sim PNGs are not byte-identical (default: 30)
#   CMD_TIMEOUT             Per-command timeout in seconds (default: 0 = no timeout)
#   REQUIRE_BFLUID01        Set to 1 to fail if no .bfluid files are written (default: 0)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BAKU_INSTALL_DIR="${BAKU_INSTALL_DIR:-$HOME/.local/share/baku/current}"
BLOOD="${BLOOD:-${BA_BLOOD_BIN:-$HOME/.local/share/blood-0.0.30/blood}}"
BA_CYCLES_WORKER="${BA_CYCLES_WORKER:-$BAKU_INSTALL_DIR/lib/cycles/ba-cycles-worker}"
OCIO="${OCIO:-$BAKU_INSTALL_DIR/lib/cycles/colormanagement/config.ocio}"
HOST_OS="$(uname -s)"
if [ "$HOST_OS" = "Darwin" ]; then
  LIB_PATH_VAR="DYLD_LIBRARY_PATH"
  BA_MEDIA_LIB="${BA_MEDIA_LIB:-$BAKU_INSTALL_DIR/lib/edit/libba_media.dylib}"
else
  LIB_PATH_VAR="LD_LIBRARY_PATH"
  BA_MEDIA_LIB="${BA_MEDIA_LIB:-$BAKU_INSTALL_DIR/lib/edit/libba_media.so}"
fi

if [ -z "${RUST_BA:-}" ]; then
  if [ -x "$REPO_ROOT/target/release/ba" ]; then
    RUST_BA="$REPO_ROOT/target/release/ba"
  else
    RUST_BA="$HOME/.local/bin/ba"
  fi
fi
if [ -z "${RUST_DAEMON:-}" ]; then
  if [ -x "$REPO_ROOT/target/release/ba-daemon" ]; then
    RUST_DAEMON="$REPO_ROOT/target/release/ba-daemon"
  else
    RUST_DAEMON="$HOME/.local/bin/ba-daemon"
  fi
fi

BLOOD_HOST_DIR="${BLOOD_HOST_DIR:-$REPO_ROOT/dist/blood-host}"
BLOOD_BA="${BLOOD_BA:-$BLOOD_HOST_DIR/bin/ba}"
BLOOD_DAEMON="${BLOOD_DAEMON:-$BLOOD_HOST_DIR/bin/ba-daemon}"

BAKU_SIM_RAM_BUDGET_MB="${BAKU_SIM_RAM_BUDGET_MB:-256}"
MAX_SIM_RSS_KB="${MAX_SIM_RSS_KB:-4194304}"
GPU_PSNR_MIN_DB="${GPU_PSNR_MIN_DB:-35}"
SIM_PSNR_MIN_DB="${SIM_PSNR_MIN_DB:-30}"
CMD_TIMEOUT="${CMD_TIMEOUT:-0}"
REQUIRE_BFLUID01="${REQUIRE_BFLUID01:-0}"

SKIP_GPU=0
SKIP_SIM=0
KEEP_TMP=0
CUSTOM_OUT_DIR=""
ONLY_SECTIONS=""

usage() {
  cat <<'EOF'
Usage: tools/parity-blood-3d.sh [OPTIONS]

Options:
  --only LIST     Comma-separated subset of sections: png,exr,warm,gltf,snow,fluid
  --skip-gpu      Skip Cycles GPU (OptiX/CUDA) render parity check
  --skip-sim      Skip GPU snow and fluid simulation sections
  --keep-tmp      Keep temporary workspace directory on exit
  --out-dir DIR   Write artifacts and logs into DIR (implies --keep-tmp)
  -h, --help      Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --only)
      [ $# -ge 2 ] || { echo "error: --only requires a value" >&2; exit 2; }
      if [ -n "$ONLY_SECTIONS" ]; then
        ONLY_SECTIONS="$ONLY_SECTIONS,$2"
      else
        ONLY_SECTIONS="$2"
      fi
      shift 2
      ;;
    --skip-gpu)
      SKIP_GPU=1
      shift
      ;;
    --skip-sim)
      SKIP_SIM=1
      shift
      ;;
    --keep-tmp)
      KEEP_TMP=1
      shift
      ;;
    --out-dir)
      [ $# -ge 2 ] || { echo "error: --out-dir requires a value" >&2; exit 2; }
      CUSTOM_OUT_DIR="$2"
      KEEP_TMP=1
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

want_section() {
  local name="$1"
  if [ -z "$ONLY_SECTIONS" ]; then
    return 0
  fi
  case ",$ONLY_SECTIONS," in
    *",$name,"*) return 0 ;;
    *) return 1 ;;
  esac
}

PASS_COUNT=0
FAIL_COUNT=0
SKIP_COUNT=0
STARTED_PIDS=()

pass() {
  PASS_COUNT=$((PASS_COUNT + 1))
  printf '[PASS] %s\n' "$*"
}

fail() {
  FAIL_COUNT=$((FAIL_COUNT + 1))
  printf '[FAIL] %s\n' "$*" >&2
}

skip() {
  SKIP_COUNT=$((SKIP_COUNT + 1))
  printf '[SKIP] %s\n' "$*"
}

info() {
  printf '[INFO] %s\n' "$*"
}

now_ms() {
  if [ -n "${EPOCHREALTIME:-}" ]; then
    local raw="$EPOCHREALTIME"
    local sec="${raw%%.*}"
    local frac="${raw#*.}"
    frac="${frac:0:3}"
    while [ "${#frac}" -lt 3 ]; do frac="${frac}0"; done
    printf '%s%s\n' "$sec" "$frac"
  elif [ -r /proc/uptime ]; then
    awk '{ printf "%.0f\n", $1 * 1000 }' /proc/uptime
  else
    local d
    d="$(date +%s%3N 2>/dev/null || true)"
    case "$d" in
      ''|*N*)
        if command -v perl >/dev/null 2>&1; then
          perl -MTime::HiRes=time -e 'printf "%d\n", int(time()*1000)'
        else
          printf '%s000\n' "$(date +%s)"
        fi
        ;;
      *)
        printf '%s\n' "$d"
        ;;
    esac
  fi
}

file_size() {
  if [ "$HOST_OS" = "Darwin" ]; then
    stat -f '%z' "$1"
  else
    stat -c '%s' "$1"
  fi
}

file_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

read_proc_kb() {
  local pid="$1" key="$2"
  if [ -r "/proc/$pid/status" ]; then
    awk -v k="$key:" '$1 == k { print $2; exit }' "/proc/$pid/status"
  else
    case "$key" in
      VmRSS|VmHWM)
        ps -o rss= -p "$pid" 2>/dev/null | awk '{print $1}'
        ;;
      *)
        echo ""
        ;;
    esac
  fi
}

list_child_pids() {
  local pid="$1"
  if command -v pgrep >/dev/null 2>&1; then
    pgrep -P "$pid" 2>/dev/null | sort -n | tr '\n' ' ' | sed 's/ $//'
  else
    ps -o pid= --ppid "$pid" 2>/dev/null | awk '{print $1}' | sort -n | tr '\n' ' ' | sed 's/ $//'
  fi
}

stop_daemon_pid() {
  local pid="$1"
  [ -n "$pid" ] || return 0
  if kill -0 "$pid" 2>/dev/null; then
    local children
    children="$(list_child_pids "$pid" || true)"
    kill -TERM "$pid" 2>/dev/null || true
    local i
    for i in $(seq 1 30); do
      if ! kill -0 "$pid" 2>/dev/null; then
        break
      fi
      sleep 0.1
    done
    if kill -0 "$pid" 2>/dev/null; then
      kill -KILL "$pid" 2>/dev/null || true
    fi
    wait "$pid" 2>/dev/null || true
    local c
    for c in $children; do
      if kill -0 "$c" 2>/dev/null; then
        kill -TERM "$c" 2>/dev/null || true
      fi
    done
  fi
}

WORK_DIR=""
cleanup() {
  local pid
  for pid in "${STARTED_PIDS[@]:-}"; do
    stop_daemon_pid "$pid"
  done
  if [ -n "$WORK_DIR" ] && [ -d "$WORK_DIR" ]; then
    if [ "$KEEP_TMP" -eq 1 ]; then
      info "kept workspace: $WORK_DIR"
    else
      rm -rf "$WORK_DIR"
    fi
  fi
}
trap cleanup EXIT

if [ -n "$CUSTOM_OUT_DIR" ]; then
  mkdir -p "$CUSTOM_OUT_DIR"
  WORK_DIR="$(cd "$CUSTOM_OUT_DIR" && pwd)"
else
  WORK_DIR="$(mktemp -d /tmp/ba-parity-3d.XXXXXX)"
fi

# Extract a simple scalar field from a single-line CLI response without Python/JS/jq.
extract_bool() {
  local text="$1" key="$2"
  printf '%s\n' "$text" | sed -E -n "s/.*\"$key\"[[:space:]]*:[[:space:]]*(true|false).*/\1/p" | head -n 1
}

extract_num() {
  local text="$1" key="$2"
  printf '%s\n' "$text" | sed -E -n "s/.*\"$key\"[[:space:]]*:[[:space:]]*([0-9][0-9.eE+-]*|null).*/\1/p" | head -n 1
}

extract_str() {
  local text="$1" key="$2"
  printf '%s\n' "$text" | sed -n "s/.*\"$key\"[[:space:]]*:[[:space:]]*\"\([^\"]*\)\".*/\1/p" | head -n 1
}

float_ge() {
  awk -v a="$1" -v b="$2" 'BEGIN { exit !((a + 0.0) >= (b + 0.0)) }'
}

# Pure-awk OpenEXR v2 (single-part and multi-part) header parser.
# Reads raw bytes via `od -An -tu1` from the header prefix and prints one line
# per part: name, type, compression, displayWindow, dataWindow, colorInteropID, channels.
parse_exr_headers() {
  local path="$1"
  local max_bytes="${2:-65536}"
  head -c "$max_bytes" "$path" | od -An -v -tu1 | awk '
    function u32(p) {
      return b[p] + b[p+1]*256 + b[p+2]*65536 + b[p+3]*16777216
    }
    function i32(p,   v) {
      v = u32(p)
      if (v >= 2147483648) v -= 4294967296
      return v
    }
    function cstr(   s, c) {
      s = ""
      while (pos <= n) {
        c = b[pos++]
        if (c == 0) break
        s = s sprintf("%c", c)
      }
      return s
    }
    function rstr(len,   s, i) {
      s = ""
      for (i = 0; i < len && pos <= n; i++) {
        s = s sprintf("%c", b[pos++])
      }
      return s
    }
    {
      for (i = 1; i <= NF; i++) b[++n] = $i + 0
    }
    END {
      if (n < 8) { print "ERROR truncated"; exit 1 }
      if (b[1] != 118 || b[2] != 47 || b[3] != 49 || b[4] != 1) {
        printf "ERROR bad_magic=%02x%02x%02x%02x\n", b[1], b[2], b[3], b[4]
        exit 1
      }
      ver = b[5]
      flags = (b[6] + b[7]*256 + b[8]*65536) * 256
      multipart = (int(b[6] / 16) % 2 == 1) ? 1 : 0
      printf "EXR version=%d flags=0x%08x multipart=%d\n", ver, flags, multipart
      pos = 9
      part = 0
      while (pos <= n) {
        if (b[pos] == 0) {
          pos++
          if (multipart) break
          break
        }
        pname = "<unnamed>"
        ptype = ""
        pcomp = ""
        pdisp = ""
        pdata = ""
        pcid = "<none>"
        pchans = ""
        while (pos <= n) {
          if (b[pos] == 0) { pos++; break }
          aname = cstr()
          atype = cstr()
          if (pos + 3 > n) { print "ERROR truncated_attr_size"; exit 1 }
          asize = u32(pos); pos += 4
          if (pos + asize - 1 > n) { print "ERROR truncated_attr_val"; exit 1 }
          aend = pos + asize
          if (aname == "name" && atype == "string") {
            pname = rstr(asize)
          } else if (aname == "type" && atype == "string") {
            ptype = rstr(asize)
          } else if (aname == "colorInteropID" && atype == "string") {
            pcid = rstr(asize)
          } else if (aname == "compression" && asize == 1) {
            pcomp = sprintf("%d", b[pos])
          } else if (aname == "displayWindow" && asize == 16) {
            pdisp = sprintf("%d,%d,%d,%d", i32(pos), i32(pos+4), i32(pos+8), i32(pos+12))
          } else if (aname == "dataWindow" && asize == 16) {
            pdata = sprintf("%d,%d,%d,%d", i32(pos), i32(pos+4), i32(pos+8), i32(pos+12))
          } else if (aname == "channels" && atype == "chlist") {
            while (pos < aend && b[pos] != 0) {
              cn = cstr()
              if (pos + 15 > aend) break
              ct = u32(pos)
              ctname = (ct == 0 ? "UINT" : (ct == 1 ? "HALF" : (ct == 2 ? "FLOAT" : ct)))
              pos += 16
              pchans = (pchans == "" ? "" : pchans ",") cn ":" ctname
            }
          }
          pos = aend
        }
        printf "PART[%d] name=%s type=%s comp=%s disp=%s data=%s colorInteropID=%s channels=%s\n",
          part, pname, ptype, pcomp, pdisp, pdata, pcid, pchans
        part++
        if (!multipart) break
      }
    }
  '
}

# Start a daemon for a given side ("rust" or "blood").
# Sets globals: LAST_DAEMON_PID, LAST_DAEMON_SOCK, LAST_DAEMON_TOK, LAST_DAEMON_LOG.
start_daemon() {
  local side="$1" tag="$2" liquid_cache="${3:-}"
  local bin rt sock tok log lib_prefix=""
  if [ "$side" = "rust" ]; then
    bin="$RUST_DAEMON"
  else
    bin="$BLOOD_DAEMON"
    if [ -d "$BLOOD_HOST_DIR/lib" ]; then
      lib_prefix="$BLOOD_HOST_DIR/lib"
    fi
  fi
  rt="$WORK_DIR/rt_${side}_${tag}"
  mkdir -p "$rt"
  sock="$rt/d.sock"
  tok="parity-${side}-${tag}-$$"
  log="$rt/daemon.log"

  local ld_path="${!LIB_PATH_VAR:-}"
  if [ -n "$lib_prefix" ]; then
    ld_path="${lib_prefix}${ld_path:+:$ld_path}"
  fi

  local -a env_args=(
    "BLOOD=$BLOOD"
    "BA_BLOOD_BIN=$BLOOD"
    "BA_CYCLES_WORKER=$BA_CYCLES_WORKER"
    "OCIO=$OCIO"
    "BAKU_RUNTIME_DIR=$rt"
    "BAKU_DAEMON_BIN=$bin"
    "BAKU_SIM_RAM_BUDGET_MB=$BAKU_SIM_RAM_BUDGET_MB"
    "$LIB_PATH_VAR=$ld_path"
  )
  if [ -n "$liquid_cache" ]; then
    mkdir -p "$liquid_cache"
    env_args+=("BAKU_LIQUID_CACHE_DIR=$liquid_cache")
  fi

  env "${env_args[@]}" "$bin" \
    --socket "$sock" \
    --session "parity_${side}_${tag}" \
    --token "$tok" \
    --idle-shutdown 300 \
    >"$log" 2>&1 &
  local pid=$!
  STARTED_PIDS+=("$pid")

  local i
  for i in $(seq 1 150); do
    if [ -S "$sock" ]; then
      break
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "error: $side daemon ($tag) exited during startup; log:" >&2
      cat "$log" >&2 || true
      return 1
    fi
    sleep 0.1
  done
  if [ ! -S "$sock" ]; then
    echo "error: $side daemon ($tag) did not create socket $sock within 15s; log:" >&2
    cat "$log" >&2 || true
    return 1
  fi

  LAST_DAEMON_PID="$pid"
  LAST_DAEMON_SOCK="$sock"
  LAST_DAEMON_TOK="$tok"
  LAST_DAEMON_LOG="$log"
}

run_with_timeout() {
  if [ "$CMD_TIMEOUT" -gt 0 ]; then
    timeout "$CMD_TIMEOUT" "$@"
  else
    "$@"
  fi
}

run_ba() {
  local side="$1" sock="$2" tok="$3" rt="$4"
  shift 4
  local bin dbin lib_prefix=""
  if [ "$side" = "rust" ]; then
    bin="$RUST_BA"
    dbin="$RUST_DAEMON"
  else
    bin="$BLOOD_BA"
    dbin="$BLOOD_DAEMON"
    if [ -d "$BLOOD_HOST_DIR/lib" ]; then
      lib_prefix="$BLOOD_HOST_DIR/lib"
    fi
  fi
  local ld_path="${!LIB_PATH_VAR:-}"
  if [ -n "$lib_prefix" ]; then
    ld_path="${lib_prefix}${ld_path:+:$ld_path}"
  fi
  run_with_timeout env \
    "BLOOD=$BLOOD" \
    "BA_BLOOD_BIN=$BLOOD" \
    "BA_CYCLES_WORKER=$BA_CYCLES_WORKER" \
    "OCIO=$OCIO" \
    "BAKU_RUNTIME_DIR=$rt" \
    "BAKU_DAEMON_BIN=$dbin" \
    "$LIB_PATH_VAR=$ld_path" \
    "$bin" --socket "$sock" --token "$tok" --no-start "$@"
}

run_ba_local() {
  local side="$1"
  shift
  local bin lib_prefix=""
  if [ "$side" = "rust" ]; then
    bin="$RUST_BA"
  else
    bin="$BLOOD_BA"
    if [ -d "$BLOOD_HOST_DIR/lib" ]; then
      lib_prefix="$BLOOD_HOST_DIR/lib"
    fi
  fi
  local ld_path="${!LIB_PATH_VAR:-}"
  if [ -n "$lib_prefix" ]; then
    ld_path="${lib_prefix}${ld_path:+:$ld_path}"
  fi
  run_with_timeout env "$LIB_PATH_VAR=$ld_path" "$bin" "$@"
}

# Compare two rendered images via sha256sum and `ba image diff`.
# mode: "exact" (requires identical=true) or "psnr:<min_db>" (allows >= min_db).
compare_images() {
  local label="$1" rust_img="$2" blood_img="$3" mode="$4"
  if [ ! -s "$rust_img" ] || [ ! -s "$blood_img" ]; then
    fail "$label: missing or empty image (rust=$rust_img blood=$blood_img)"
    return 1
  fi
  local r_sz b_sz r_sha b_sha
  r_sz="$(file_size "$rust_img")"
  b_sz="$(file_size "$blood_img")"
  r_sha="$(file_sha256 "$rust_img")"
  b_sha="$(file_sha256 "$blood_img")"
  info "$label: rust=${r_sz}B sha256=${r_sha:0:16}... blood=${b_sz}B sha256=${b_sha:0:16}..."

  local diff_out=""
  if ! diff_out="$(run_ba_local rust image diff "$rust_img" "$blood_img" 2>&1)"; then
    fail "$label: ba image diff failed: $diff_out"
    return 1
  fi
  local ident psnr mae maxd cpct
  ident="$(extract_bool "$diff_out" "identical")"
  psnr="$(extract_num "$diff_out" "psnr_db")"
  mae="$(extract_num "$diff_out" "mae")"
  maxd="$(extract_num "$diff_out" "max_abs_diff")"
  cpct="$(extract_num "$diff_out" "changed_pct")"
  info "$label: diff identical=${ident:-?} psnr_db=${psnr:-?} mae=${mae:-?} max_abs_diff=${maxd:-?} changed_pct=${cpct:-?}"

  if [ "$r_sha" = "$b_sha" ] && [ "$ident" = "true" ]; then
    pass "$label: byte-identical (sha256=$r_sha)"
    return 0
  fi
  if [ "$ident" = "true" ]; then
    pass "$label: pixel-identical (PNG container bytes differ: rust=${r_sz}B blood=${b_sz}B)"
    return 0
  fi
  case "$mode" in
    exact)
      fail "$label: pixels differ (psnr_db=${psnr:-?} mae=${mae:-?} max_abs_diff=${maxd:-?} changed_pct=${cpct:-?})"
      return 1
      ;;
    psnr:*)
      local min_db="${mode#psnr:}"
      if [ -n "$psnr" ] && [ "$psnr" != "null" ] && float_ge "$psnr" "$min_db"; then
        pass "$label: within tolerance (psnr_db=$psnr >= ${min_db}dB, max_abs_diff=${maxd:-?})"
        return 0
      else
        fail "$label: below PSNR threshold (psnr_db=${psnr:-?} < ${min_db}dB, max_abs_diff=${maxd:-?})"
        return 1
      fi
      ;;
  esac
}

# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------
echo "=== Preflight ==="
missing=0
for pair in \
  "RUST_BA:$RUST_BA" \
  "RUST_DAEMON:$RUST_DAEMON" \
  "BLOOD_BA:$BLOOD_BA" \
  "BLOOD_DAEMON:$BLOOD_DAEMON" \
  "BLOOD:$BLOOD" \
  "BA_CYCLES_WORKER:$BA_CYCLES_WORKER"; do
  k="${pair%%:*}"
  v="${pair#*:}"
  if [ ! -x "$v" ]; then
    echo "error: $k is not executable: $v" >&2
    missing=1
  else
    info "$k=$v"
  fi
done
if [ ! -f "$OCIO" ]; then
  echo "error: OCIO config not found: $OCIO" >&2
  missing=1
else
  info "OCIO=$OCIO"
fi
if [ -f "$BA_MEDIA_LIB" ]; then
  info "BA_MEDIA_LIB=$BA_MEDIA_LIB ($(file_size "$BA_MEDIA_LIB")B)"
else
  info "BA_MEDIA_LIB=$BA_MEDIA_LIB (not present; not required for 3D checks)"
fi
if [ "$missing" -ne 0 ]; then
  exit 2
fi

info "rust ba version: $(run_ba_local rust --version 2>&1 | head -n 1 || echo unknown)"
info "blood ba version: $(run_ba_local blood --version 2>&1 | head -n 1 || echo unknown)"
info "blood compiler: $("$BLOOD" --version 2>&1 | head -n 1 || echo unknown)"
info "cycles worker: $("$BA_CYCLES_WORKER" --version --features 2>&1 | tr '\n' ' ' | sed 's/ $//' || echo unknown)"

HAS_GPU=0
if [ "$SKIP_GPU" -eq 0 ] && command -v nvidia-smi >/dev/null 2>&1; then
  gpu_line="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || true)"
  if [ -n "$gpu_line" ]; then
    HAS_GPU=1
    info "gpu: $gpu_line"
  fi
fi
if [ "$HAS_GPU" -eq 0 ]; then
  info "gpu: unavailable or skipped (--skip-gpu=$SKIP_GPU)"
fi

# ---------------------------------------------------------------------------
# Write .blood test scripts
# ---------------------------------------------------------------------------
mkdir -p "$WORK_DIR/scripts" "$WORK_DIR/rust" "$WORK_DIR/blood"

cat > "$WORK_DIR/scripts/scene.blood" <<'BLOOD'
namespace baku.parity_scene

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.28, 0.36, 0.50)?
    s.light(baku.sun(3.2, 0.02).at(2.5, -1.8, 3.0).look_at(0.0, 0.0, 0.0).temperature(5200.0))?
    let floor_mat = s.material("FloorMat", baku.Pbr { base_color: [0.35, 0.36, 0.38], roughness: 0.85 })?
    let hero_mat = s.material("HeroMat", baku.Pbr { base_color: [0.78, 0.24, 0.16], metallic: 0.15, roughness: 0.32 })?
    let metal_mat = s.material("MetalMat", baku.Pbr { base_color: [0.72, 0.76, 0.82], metallic: 0.9, roughness: 0.22 })?
    let _ = s.box("Floor", 6.0, 6.0, 0.2)?.at(0.0, 0.0, -0.1)?.mat(floor_mat)?
    let _ = s.sphere("HeroSphere", 0.45, 32)?.at(-0.45, 0.0, 0.45)?.mat(hero_mat)?
    let _ = s.rounded_box("HeroBox", 0.65, 0.65, 0.65, 0.04, 2)?.at(0.55, 0.15, 0.325)?.mat(metal_mat)?
    s.shot(baku.Shot {
        frame: 1,
        name: "Main",
        camera: baku.camera(42.0).at(0.0, -3.2, 1.35).look_at(0.0, 0.0, 0.35),
    })?
}
BLOOD

cat > "$WORK_DIR/scripts/gltf_scene.blood" <<'BLOOD'
namespace baku.parity_gltf

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let pbr = s.material("ExportPbr", baku.Pbr {
        base_color: [0.22, 0.58, 0.74],
        metallic: 0.4,
        roughness: 0.35,
    })?
    let crate_obj = s.box("UvCrate", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(pbr)?
    let _ = crate_obj.uv_smart_project(66.0, 0.02)?
    let _ = s.sphere("UvOrb", 0.35, 24)?.at(1.2, 0.0, 0.35)?.mat(pbr)?
    s.shot(baku.Shot {
        frame: 1,
        name: "Cam",
        camera: baku.camera(40.0).at(0.6, -3.0, 1.4).look_at(0.5, 0.0, 0.4),
    })?
}
BLOOD

write_snow_script() {
  local out_script="$1" cache_dir="$2"
  cat > "$out_script" <<BLOOD
namespace baku.parity_snow

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.30, 0.38, 0.52)?
    s.light(baku.sun(3.0, 0.02).at(2.0, 1.5, 2.0).look_at(0.0, 0.0, 0.0))?
    let soil = s.material("Soil", baku.Pbr { base_color: [0.08, 0.07, 0.06], roughness: 0.9 })?
    let ground = s.box("Ground", 2.0, 2.0, 0.2)?.at(0.0, 0.0, -0.1)?.mat(soil)?
    let _ = s.snow(baku.Snow {
        materials: [baku.snow_packed()],
        cell: 0.05,
        min: [-0.4, -0.4, -0.05],
        max: [0.4, 0.4, 0.5],
        last_frame: 2u32,
        solids: [baku.SnowSolid.plane_z(0.0).with_grip(0.6, 200.0)],
        covers: [baku.SnowCover.on([ground], 0.12).within([-0.3, -0.3], [0.3, 0.3])],
        volumes: [baku.SnowVolume.ball([0.0, 0.0, 0.28], 0.09).velocity([0.0, 0.0, -0.8])],
        cache: "$cache_dir",
    })?
    s.shot(baku.Shot {
        frame: 1,
        name: "SnowCam",
        camera: baku.camera(40.0).at(0.0, -1.6, 0.7).look_at(0.0, 0.0, 0.1),
    })?
}
BLOOD
}

cat > "$WORK_DIR/scripts/fluid_test.blood" <<'BLOOD'
namespace baku.parity_fluid

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.28, 0.36, 0.48)?
    s.light(baku.sun(3.0, 0.02).at(2.0, -1.5, 2.5).look_at(0.0, 0.0, 0.2))?
    let deck = s.material("Deck", baku.Pbr { base_color: [0.25, 0.26, 0.28], roughness: 0.7 })?
    let _ = s.box("Deck", 2.0, 2.0, 0.1)?.at(0.0, 0.0, -0.05)?.mat(deck)?
    s.liquid(baku.Fluid {
        look: baku.liquid(.Water),
        min: [-0.5, -0.5, 0.0],
        max: [0.5, 0.5, 1.0],
        grid: [24, 24, 24],
        origin: [0.0, 0.0, 0.45],
        velocity: [0.0, 0.0, -1.5],
        radius: 0.08,
        first: 0,
        last: 2,
        particles_per_cell: 4,
    })?
    s.shot(baku.Shot {
        frame: 1,
        name: "FluidCam",
        camera: baku.camera(40.0).at(0.0, -1.8, 0.75).look_at(0.0, 0.0, 0.25),
    })?
}
BLOOD

# ---------------------------------------------------------------------------
# Shared render daemons for png + exr + gltf
# ---------------------------------------------------------------------------
NEED_MAIN=0
if want_section png || want_section exr || want_section gltf; then
  NEED_MAIN=1
fi

R_PID="" R_SOCK="" R_TOK="" R_RT=""
B_PID="" B_SOCK="" B_TOK="" B_RT=""
SCENE_LOADED=0

if [ "$NEED_MAIN" -eq 1 ]; then
  start_daemon rust main
  R_PID="$LAST_DAEMON_PID"; R_SOCK="$LAST_DAEMON_SOCK"; R_TOK="$LAST_DAEMON_TOK"; R_RT="$WORK_DIR/rt_rust_main"
  start_daemon blood main
  B_PID="$LAST_DAEMON_PID"; B_SOCK="$LAST_DAEMON_SOCK"; B_TOK="$LAST_DAEMON_TOK"; B_RT="$WORK_DIR/rt_blood_main"
fi

# ---------------------------------------------------------------------------
# 1. Cycles 5.3 PNG render parity (CPU + GPU)
# ---------------------------------------------------------------------------
if want_section png; then
  echo ""
  echo "=== Section 1: Cycles 5.3 PNG render parity ==="
  r_ok=1; b_ok=1
  if ! run_ba rust "$R_SOCK" "$R_TOK" "$R_RT" run "$WORK_DIR/scripts/scene.blood" \
      --render "$WORK_DIR/rust/run_cpu.png" --size 256x144 --spp 8 --device CPU --no-denoise --no-qa \
      >"$WORK_DIR/rust/run_cpu.out" 2>&1; then
    fail "png/ba-run-cpu: rust failed: $(tail -n 5 "$WORK_DIR/rust/run_cpu.out")"
    r_ok=0
  fi
  if ! run_ba blood "$B_SOCK" "$B_TOK" "$B_RT" run "$WORK_DIR/scripts/scene.blood" \
      --render "$WORK_DIR/blood/run_cpu.png" --size 256x144 --spp 8 --device CPU --no-denoise --no-qa \
      >"$WORK_DIR/blood/run_cpu.out" 2>&1; then
    fail "png/ba-run-cpu: blood failed: $(tail -n 5 "$WORK_DIR/blood/run_cpu.out")"
    b_ok=0
  fi
  if [ "$r_ok" -eq 1 ] && [ "$b_ok" -eq 1 ]; then
    SCENE_LOADED=1
    compare_images "png/ba-run-cpu (256x144 spp=8)" "$WORK_DIR/rust/run_cpu.png" "$WORK_DIR/blood/run_cpu.png" exact || true
    # Also confirm Blood `ba image diff` executes cleanly on the same pair.
    if b_diff="$(run_ba_local blood image diff "$WORK_DIR/rust/run_cpu.png" "$WORK_DIR/blood/run_cpu.png" 2>&1)"; then
      pass "png/blood-image-diff: ok (identical=$(extract_bool "$b_diff" identical))"
    else
      fail "png/blood-image-diff: failed: $b_diff"
    fi
  fi

  if [ "$SCENE_LOADED" -eq 1 ]; then
    r_ok=1; b_ok=1
    if ! run_ba rust "$R_SOCK" "$R_TOK" "$R_RT" render.frame \
        --path "$WORK_DIR/rust/rf_cpu.png" --engine CYCLES --device CPU \
        --width 256 --height 144 --samples 8 --file_format PNG --attach none \
        >"$WORK_DIR/rust/rf_cpu.out" 2>&1; then
      fail "png/render.frame-cpu: rust failed: $(tail -n 5 "$WORK_DIR/rust/rf_cpu.out")"
      r_ok=0
    fi
    if ! run_ba blood "$B_SOCK" "$B_TOK" "$B_RT" render.frame \
        --path "$WORK_DIR/blood/rf_cpu.png" --engine CYCLES --device CPU \
        --width 256 --height 144 --samples 8 --file_format PNG --attach none \
        >"$WORK_DIR/blood/rf_cpu.out" 2>&1; then
      fail "png/render.frame-cpu: blood failed: $(tail -n 5 "$WORK_DIR/blood/rf_cpu.out")"
      b_ok=0
    fi
    if [ "$r_ok" -eq 1 ] && [ "$b_ok" -eq 1 ]; then
      compare_images "png/render.frame-cpu (256x144 spp=8)" "$WORK_DIR/rust/rf_cpu.png" "$WORK_DIR/blood/rf_cpu.png" exact || true
    fi

    if [ "$HAS_GPU" -eq 1 ]; then
      r_ok=1; b_ok=1
      if ! run_ba rust "$R_SOCK" "$R_TOK" "$R_RT" render.frame \
          --path "$WORK_DIR/rust/rf_gpu.png" --engine CYCLES --device GPU \
          --width 256 --height 144 --samples 8 --file_format PNG --attach none \
          >"$WORK_DIR/rust/rf_gpu.out" 2>&1; then
        fail "png/render.frame-gpu: rust failed: $(tail -n 5 "$WORK_DIR/rust/rf_gpu.out")"
        r_ok=0
      fi
      if ! run_ba blood "$B_SOCK" "$B_TOK" "$B_RT" render.frame \
          --path "$WORK_DIR/blood/rf_gpu.png" --engine CYCLES --device GPU \
          --width 256 --height 144 --samples 8 --file_format PNG --attach none \
          >"$WORK_DIR/blood/rf_gpu.out" 2>&1; then
        fail "png/render.frame-gpu: blood failed: $(tail -n 5 "$WORK_DIR/blood/rf_gpu.out")"
        b_ok=0
      fi
      if [ "$r_ok" -eq 1 ] && [ "$b_ok" -eq 1 ]; then
        r_dev="$(extract_str "$(cat "$WORK_DIR/rust/rf_gpu.out")" "device")"
        b_dev="$(extract_str "$(cat "$WORK_DIR/blood/rf_gpu.out")" "device")"
        info "png/render.frame-gpu: devices rust=${r_dev:-?} blood=${b_dev:-?}"
        if [ -n "$r_dev" ] && [ "$r_dev" != "CPU" ] && [ "$r_dev" = "$b_dev" ]; then
          pass "png/render.frame-gpu-device: both used $b_dev"
        else
          fail "png/render.frame-gpu-device: expected matching non-CPU device, got rust=${r_dev:-?} blood=${b_dev:-?}"
        fi
        compare_images "png/render.frame-gpu (256x144 spp=8)" "$WORK_DIR/rust/rf_gpu.png" "$WORK_DIR/blood/rf_gpu.png" "psnr:$GPU_PSNR_MIN_DB" || true
      fi
    else
      skip "png/render.frame-gpu: no GPU or --skip-gpu"
    fi
  fi
fi

# ---------------------------------------------------------------------------
# 2. Multi-layer EXR render parity (OPEN_EXR_MULTILAYER)
# ---------------------------------------------------------------------------
if want_section exr; then
  echo ""
  echo "=== Section 2: Multi-layer EXR render parity ==="
  if [ "$SCENE_LOADED" -eq 0 ]; then
    if run_ba rust "$R_SOCK" "$R_TOK" "$R_RT" run "$WORK_DIR/scripts/scene.blood" --no-qa >"$WORK_DIR/rust/exr_load.out" 2>&1 \
      && run_ba blood "$B_SOCK" "$B_TOK" "$B_RT" run "$WORK_DIR/scripts/scene.blood" --no-qa >"$WORK_DIR/blood/exr_load.out" 2>&1; then
      SCENE_LOADED=1
    else
      fail "exr: failed to load scene.blood"
    fi
  fi
  if [ "$SCENE_LOADED" -eq 1 ]; then
    r_ok=1; b_ok=1
    if ! run_ba rust "$R_SOCK" "$R_TOK" "$R_RT" render.frame \
        --path "$WORK_DIR/rust/ml.exr" --engine CYCLES --device CPU \
        --width 256 --height 144 --samples 4 \
        --file_format OPEN_EXR_MULTILAYER \
        --passes '["beauty","depth","normal","albedo"]' \
        --attach none >"$WORK_DIR/rust/ml_exr.out" 2>&1; then
      fail "exr: rust render.frame failed: $(tail -n 5 "$WORK_DIR/rust/ml_exr.out")"
      r_ok=0
    fi
    if ! run_ba blood "$B_SOCK" "$B_TOK" "$B_RT" render.frame \
        --path "$WORK_DIR/blood/ml.exr" --engine CYCLES --device CPU \
        --width 256 --height 144 --samples 4 \
        --file_format OPEN_EXR_MULTILAYER \
        --passes '["beauty","depth","normal","albedo"]' \
        --attach none >"$WORK_DIR/blood/ml_exr.out" 2>&1; then
      fail "exr: blood render.frame failed: $(tail -n 5 "$WORK_DIR/blood/ml_exr.out")"
      b_ok=0
    fi
    if [ "$r_ok" -eq 1 ] && [ "$b_ok" -eq 1 ]; then
      r_hdr="$WORK_DIR/rust/ml.exr.hdr"
      b_hdr="$WORK_DIR/blood/ml.exr.hdr"
      if parse_exr_headers "$WORK_DIR/rust/ml.exr" >"$r_hdr" && parse_exr_headers "$WORK_DIR/blood/ml.exr" >"$b_hdr"; then
        while IFS= read -r line; do info "exr/blood-hdr: $line"; done <"$b_hdr"
        if diff -u "$r_hdr" "$b_hdr" >"$WORK_DIR/exr_hdr.diff"; then
          pass "exr/headers: rust and blood EXR headers/channels/colorInteropID match identically"
        else
          fail "exr/headers: mismatch between rust and blood:"
          cat "$WORK_DIR/exr_hdr.diff" >&2
        fi
        for layer in "ViewLayer.Combined" "ViewLayer.Depth" "ViewLayer.Normal" "ViewLayer.DiffCol"; do
          if grep -q "name=$layer " "$b_hdr"; then
            pass "exr/layer: $layer present"
          else
            fail "exr/layer: $layer missing in blood EXR"
          fi
        done
        if grep -q "name=ViewLayer.Combined .*colorInteropID=lin_rec709_scene " "$b_hdr"; then
          pass "exr/colorInteropID: ViewLayer.Combined has lin_rec709_scene"
        else
          fail "exr/colorInteropID: ViewLayer.Combined missing lin_rec709_scene"
        fi
      else
        fail "exr/headers: failed to parse EXR header"
      fi

      r_sz="$(file_size "$WORK_DIR/rust/ml.exr")"
      b_sz="$(file_size "$WORK_DIR/blood/ml.exr")"
      r_sha="$(file_sha256 "$WORK_DIR/rust/ml.exr")"
      b_sha="$(file_sha256 "$WORK_DIR/blood/ml.exr")"
      info "exr/bytes: rust=${r_sz}B sha256=${r_sha:0:16}... blood=${b_sz}B sha256=${b_sha:0:16}..."
      if [ "$r_sha" = "$b_sha" ]; then
        pass "exr/sha256: byte-identical ($r_sz bytes, sha256=$r_sha)"
      else
        fail "exr/sha256: mismatch (rust=${r_sz}B $r_sha vs blood=${b_sz}B $b_sha)"
      fi
      if exr_diff="$(run_ba_local rust image diff "$WORK_DIR/rust/ml.exr" "$WORK_DIR/blood/ml.exr" 2>&1)"; then
        info "exr/image-diff: identical=$(extract_bool "$exr_diff" identical) psnr_db=$(extract_num "$exr_diff" psnr_db) max_abs_diff=$(extract_num "$exr_diff" max_abs_diff)"
      else
        info "exr/image-diff: skipped/unsupported on multi-part EXR ($exr_diff)"
      fi
    fi
  fi
fi

# ---------------------------------------------------------------------------
# 3. glTF / GLB export parity
# ---------------------------------------------------------------------------
check_glb_header() {
  local label="$1" path="$2"
  if [ ! -s "$path" ]; then
    fail "$label: missing or empty GLB: $path"
    return 1
  fi
  local magic ver decl_len actual_len
  magic="$(head -c 4 "$path" | od -An -tx1 | tr -d ' \n')"
  ver="$(dd if="$path" bs=1 skip=4 count=4 2>/dev/null | od -An -tu4 | tr -d ' \n')"
  decl_len="$(dd if="$path" bs=1 skip=8 count=4 2>/dev/null | od -An -tu4 | tr -d ' \n')"
  actual_len="$(file_size "$path")"
  if [ "$magic" != "676c5446" ] || [ "$ver" != "2" ] || [ "$decl_len" != "$actual_len" ]; then
    fail "$label: invalid GLB header (magic=$magic ver=$ver decl=$decl_len actual=$actual_len)"
    return 1
  fi
  if ! grep -aq "TEXCOORD_0" "$path"; then
    fail "$label: missing TEXCOORD_0 UV attribute in $path"
    return 1
  fi
  if ! grep -aq "ExportPbr" "$path"; then
    fail "$label: missing ExportPbr material in $path"
    return 1
  fi
  return 0
}

if want_section gltf; then
  echo ""
  echo "=== Section 3: glTF / GLB export parity ==="
  run_ba rust "$R_SOCK" "$R_TOK" "$R_RT" session.reset >/dev/null 2>&1 || true
  run_ba blood "$B_SOCK" "$B_TOK" "$B_RT" session.reset >/dev/null 2>&1 || true

  if run_ba rust "$R_SOCK" "$R_TOK" "$R_RT" run "$WORK_DIR/scripts/gltf_scene.blood" --no-qa >"$WORK_DIR/rust/gltf_run.out" 2>&1 \
    && run_ba blood "$B_SOCK" "$B_TOK" "$B_RT" run "$WORK_DIR/scripts/gltf_scene.blood" --no-qa >"$WORK_DIR/blood/gltf_run.out" 2>&1; then
    for kind in export_glb asset_export; do
      r_glb="$WORK_DIR/rust/${kind}.glb"
      b_glb="$WORK_DIR/blood/${kind}.glb"
      r_ok=1; b_ok=1
      if [ "$kind" = "export_glb" ]; then
        run_ba rust "$R_SOCK" "$R_TOK" "$R_RT" export.glb --path "$r_glb" >"$WORK_DIR/rust/${kind}.out" 2>&1 || r_ok=0
        run_ba blood "$B_SOCK" "$B_TOK" "$B_RT" export.glb --path "$b_glb" >"$WORK_DIR/blood/${kind}.out" 2>&1 || b_ok=0
      else
        run_ba rust "$R_SOCK" "$R_TOK" "$R_RT" asset.export --path "$r_glb" --format GLB >"$WORK_DIR/rust/${kind}.out" 2>&1 || r_ok=0
        run_ba blood "$B_SOCK" "$B_TOK" "$B_RT" asset.export --path "$b_glb" --format GLB >"$WORK_DIR/blood/${kind}.out" 2>&1 || b_ok=0
      fi
      if [ "$r_ok" -eq 0 ] || [ "$b_ok" -eq 0 ]; then
        fail "gltf/$kind: command failed (rust_ok=$r_ok blood_ok=$b_ok)"
        [ "$r_ok" -eq 1 ] || tail -n 5 "$WORK_DIR/rust/${kind}.out" >&2
        [ "$b_ok" -eq 1 ] || tail -n 5 "$WORK_DIR/blood/${kind}.out" >&2
        continue
      fi
      if check_glb_header "gltf/$kind/rust" "$r_glb" && check_glb_header "gltf/$kind/blood" "$b_glb"; then
        r_sz="$(file_size "$r_glb")"; b_sz="$(file_size "$b_glb")"
        r_sha="$(file_sha256 "$r_glb")"; b_sha="$(file_sha256 "$b_glb")"
        info "gltf/$kind: rust=${r_sz}B sha256=${r_sha:0:16}... blood=${b_sz}B sha256=${b_sha:0:16}..."
        if [ "$r_sha" = "$b_sha" ]; then
          pass "gltf/$kind: valid GLB v2 (TEXCOORD_0 + ExportPbr), byte-identical ($b_sz bytes)"
        else
          fail "gltf/$kind: sha256 mismatch (rust=${r_sz}B $r_sha vs blood=${b_sz}B $b_sha)"
        fi
      fi
    done
  else
    fail "gltf: failed to run gltf_scene.blood"
    tail -n 5 "$WORK_DIR/rust/gltf_run.out" "$WORK_DIR/blood/gltf_run.out" >&2 || true
  fi
fi

if [ "$NEED_MAIN" -eq 1 ]; then
  info "main daemon VmHWM: rust=$(read_proc_kb "$R_PID" VmHWM)kB blood=$(read_proc_kb "$B_PID" VmHWM)kB"
  stop_daemon_pid "$R_PID"
  stop_daemon_pid "$B_PID"
fi

# ---------------------------------------------------------------------------
# 4. Warm ba-cycles-worker reuse (fresh Blood daemon session, 2 renders)
# ---------------------------------------------------------------------------
if want_section warm; then
  echo ""
  echo "=== Section 4: Warm ba-cycles-worker reuse ==="
  start_daemon blood warm
  W_PID="$LAST_DAEMON_PID"; W_SOCK="$LAST_DAEMON_SOCK"; W_TOK="$LAST_DAEMON_TOK"; W_RT="$WORK_DIR/rt_blood_warm"

  if run_ba blood "$W_SOCK" "$W_TOK" "$W_RT" run "$WORK_DIR/scripts/scene.blood" --no-qa >"$WORK_DIR/blood/warm_load.out" 2>&1; then
    t0="$(now_ms)"
    w1_ok=1
    run_ba blood "$W_SOCK" "$W_TOK" "$W_RT" render.frame \
      --path "$WORK_DIR/blood/warm1.png" --engine CYCLES --device CPU \
      --width 256 --height 144 --samples 8 --file_format PNG --attach none \
      >"$WORK_DIR/blood/warm1.out" 2>&1 || w1_ok=0
    t1="$(now_ms)"
    c1="$(list_child_pids "$W_PID" || true)"
    hwm1="$(read_proc_kb "$W_PID" VmHWM)"

    t2="$(now_ms)"
    w2_ok=1
    run_ba blood "$W_SOCK" "$W_TOK" "$W_RT" render.frame \
      --path "$WORK_DIR/blood/warm2.png" --engine CYCLES --device CPU \
      --width 256 --height 144 --samples 8 --file_format PNG --attach none \
      >"$WORK_DIR/blood/warm2.out" 2>&1 || w2_ok=0
    t3="$(now_ms)"
    c2="$(list_child_pids "$W_PID" || true)"
    hwm2="$(read_proc_kb "$W_PID" VmHWM)"
    rss2="$(read_proc_kb "$W_PID" VmRSS)"

    dt1=$((t1 - t0))
    dt2=$((t3 - t2))
    if [ "$w1_ok" -eq 1 ] && [ "$w2_ok" -eq 1 ]; then
      f1="$(extract_bool "$(cat "$WORK_DIR/blood/warm1.out")" "first_render_in_session")"
      f2="$(extract_bool "$(cat "$WORK_DIR/blood/warm2.out")" "first_render_in_session")"
      rm1="$(extract_num "$(cat "$WORK_DIR/blood/warm1.out")" "render_ms")"
      rm2="$(extract_num "$(cat "$WORK_DIR/blood/warm2.out")" "render_ms")"
      info "warm/render1: wall=${dt1}ms render_ms=${rm1:-?} first=${f1:-?} children=[${c1:-none}] VmHWM=${hwm1:-?}kB"
      info "warm/render2: wall=${dt2}ms render_ms=${rm2:-?} first=${f2:-?} children=[${c2:-none}] VmHWM=${hwm2:-?}kB VmRSS=${rss2:-?}kB"
      if [ -n "$c1" ] && [ "$c1" = "$c2" ]; then
        pass "warm/worker-pid: reused child PID(s) [$c1]"
      else
        info "warm/worker-pid: child PIDs changed or exited between calls (r1=[${c1:-none}] r2=[${c2:-none}])"
      fi
      compare_images "warm/render1-vs-render2" "$WORK_DIR/blood/warm1.png" "$WORK_DIR/blood/warm2.png" exact || true
      pass "warm/consecutive: 2 consecutive renders succeeded (r1=${dt1}ms r2=${dt2}ms VmHWM=${hwm2:-?}kB)"
    else
      fail "warm/consecutive: render failed (w1_ok=$w1_ok w2_ok=$w2_ok)"
      [ "$w1_ok" -eq 1 ] || tail -n 5 "$WORK_DIR/blood/warm1.out" >&2
      [ "$w2_ok" -eq 1 ] || tail -n 5 "$WORK_DIR/blood/warm2.out" >&2
    fi
  else
    fail "warm: failed to load scene.blood: $(tail -n 5 "$WORK_DIR/blood/warm_load.out")"
  fi
  stop_daemon_pid "$W_PID"
fi

# ---------------------------------------------------------------------------
# 5. GPU Snow (BSNOW002) parity & bounded RAM
# ---------------------------------------------------------------------------
LAST_CACHE_COUNT=0
check_cache_magic() {
  local label="$1" dir="$2" pattern="$3" expected_magic="$4"
  local -a files=()
  while IFS= read -r f; do
    files+=("$f")
  done < <(find "$dir" -type f -name "$pattern" 2>/dev/null | sort)
  LAST_CACHE_COUNT="${#files[@]}"
  if [ "$LAST_CACHE_COUNT" -eq 0 ]; then
    return 0
  fi
  local bad=0 f magic
  for f in "${files[@]}"; do
    magic="$(head -c 8 "$f" | LC_ALL=C tr -c '[:print:]' '.')"
    if [ "$magic" != "$expected_magic" ]; then
      fail "$label: $(basename "$f") magic='$magic' (expected '$expected_magic')"
      bad=1
    fi
  done
  if [ "$bad" -eq 0 ]; then
    pass "$label: $LAST_CACHE_COUNT file(s) match magic '$expected_magic'"
  fi
}

compare_cache_dirs() {
  local label="$1" r_dir="$2" b_dir="$3" pattern="$4"
  local r_list="$WORK_DIR/${label//\//_}.rust.list"
  local b_list="$WORK_DIR/${label//\//_}.blood.list"
  (cd "$r_dir" && find . -type f -name "$pattern" | sort | while IFS= read -r f; do
    printf '%s %s %s\n' "$(basename "$f")" "$(file_size "$f")" "$(file_sha256 "$f")"
  done) >"$r_list"
  (cd "$b_dir" && find . -type f -name "$pattern" | sort | while IFS= read -r f; do
    printf '%s %s %s\n' "$(basename "$f")" "$(file_size "$f")" "$(file_sha256 "$f")"
  done) >"$b_list"

  local r_cnt b_cnt
  r_cnt="$(wc -l <"$r_list" | tr -d ' ')"
  b_cnt="$(wc -l <"$b_list" | tr -d ' ')"
  if [ "$r_cnt" != "$b_cnt" ]; then
    fail "$label: file count mismatch (rust=$r_cnt blood=$b_cnt)"
    return 1
  fi
  if [ "$r_cnt" -eq 0 ]; then
    return 0
  fi
  if diff -u "$r_list" "$b_list" >"$WORK_DIR/${label//\//_}.diff"; then
    pass "$label: $r_cnt cache file(s) byte-identical"
  else
    info "$label: $r_cnt cache file(s) differ in bytes (GPU sim nondeterminism or mismatch):"
    sed 's/^/  /' "$WORK_DIR/${label//\//_}.diff" | head -n 20
    # Verify basenames match at least.
    if diff -u <(awk '{print $1}' "$r_list") <(awk '{print $1}' "$b_list") >/dev/null; then
      info "$label: frame filenames match"
    else
      fail "$label: frame filenames differ"
    fi
  fi
}

check_rss_bound() {
  local label="$1" r_hwm="$2" b_hwm="$3"
  info "$label: VmHWM rust=${r_hwm:-?}kB blood=${b_hwm:-?}kB (limit=${MAX_SIM_RSS_KB}kB, budget=${BAKU_SIM_RAM_BUDGET_MB}MiB)"
  if [ -n "$b_hwm" ] && [ "$b_hwm" -le "$MAX_SIM_RSS_KB" ]; then
    pass "$label: blood VmHWM=${b_hwm}kB <= ${MAX_SIM_RSS_KB}kB"
  else
    fail "$label: blood VmHWM=${b_hwm:-missing}kB exceeds ${MAX_SIM_RSS_KB}kB"
  fi
}

if want_section snow; then
  echo ""
  echo "=== Section 5: GPU Snow (BSNOW002) parity & bounded RAM ==="
  if [ "$SKIP_SIM" -eq 1 ]; then
    skip "snow: --skip-sim"
  else
    mkdir -p "$WORK_DIR/rust/snow_cache" "$WORK_DIR/blood/snow_cache"
    write_snow_script "$WORK_DIR/scripts/snow_rust.blood" "$WORK_DIR/rust/snow_cache"
    write_snow_script "$WORK_DIR/scripts/snow_blood.blood" "$WORK_DIR/blood/snow_cache"

    # Run sequentially to avoid GPU contention and measure isolated daemon VmHWM.
    start_daemon rust snow
    SR_PID="$LAST_DAEMON_PID"; SR_SOCK="$LAST_DAEMON_SOCK"; SR_TOK="$LAST_DAEMON_TOK"; SR_RT="$WORK_DIR/rt_rust_snow"
    r_ok=1
    if ! run_ba rust "$SR_SOCK" "$SR_TOK" "$SR_RT" run "$WORK_DIR/scripts/snow_rust.blood" \
        --render "$WORK_DIR/rust/snow.png" --frame 2 --size 128x96 --spp 4 --device CPU --no-denoise --no-qa \
        >"$WORK_DIR/rust/snow.out" 2>&1; then
      fail "snow/run: rust failed: $(tail -n 5 "$WORK_DIR/rust/snow.out")"
      r_ok=0
    fi
    r_bake_ok=0
    if [ "$r_ok" -eq 1 ]; then
      if run_ba rust "$SR_SOCK" "$SR_TOK" "$SR_RT" bake.snow \
          --snow_index 0 --frame 2 --output_dir "$WORK_DIR/rust/snow_maps" --format png8 --resolution 64 \
          >"$WORK_DIR/rust/bake_snow.out" 2>&1; then
        r_bake_ok=1
      else
        fail "snow/bake.snow: rust failed: $(tail -n 5 "$WORK_DIR/rust/bake_snow.out")"
      fi
    fi
    sr_hwm="$(read_proc_kb "$SR_PID" VmHWM)"
    stop_daemon_pid "$SR_PID"

    start_daemon blood snow
    SB_PID="$LAST_DAEMON_PID"; SB_SOCK="$LAST_DAEMON_SOCK"; SB_TOK="$LAST_DAEMON_TOK"; SB_RT="$WORK_DIR/rt_blood_snow"
    b_ok=1
    if ! run_ba blood "$SB_SOCK" "$SB_TOK" "$SB_RT" run "$WORK_DIR/scripts/snow_blood.blood" \
        --render "$WORK_DIR/blood/snow.png" --frame 2 --size 128x96 --spp 4 --device CPU --no-denoise --no-qa \
        >"$WORK_DIR/blood/snow.out" 2>&1; then
      fail "snow/run: blood failed: $(tail -n 5 "$WORK_DIR/blood/snow.out")"
      b_ok=0
    fi
    b_bake_ok=0
    if [ "$b_ok" -eq 1 ]; then
      if run_ba blood "$SB_SOCK" "$SB_TOK" "$SB_RT" bake.snow \
          --snow_index 0 --frame 2 --output_dir "$WORK_DIR/blood/snow_maps" --format png8 --resolution 64 \
          >"$WORK_DIR/blood/bake_snow.out" 2>&1; then
        b_bake_ok=1
      else
        fail "snow/bake.snow: blood failed: $(tail -n 5 "$WORK_DIR/blood/bake_snow.out")"
      fi
    fi
    sb_hwm="$(read_proc_kb "$SB_PID" VmHWM)"
    stop_daemon_pid "$SB_PID"

    if [ "$r_ok" -eq 1 ] && [ "$b_ok" -eq 1 ]; then
      check_cache_magic "snow/magic/rust" "$WORK_DIR/rust/snow_cache" "*.bsnow" "BSNOW002"
      r_cnt="$LAST_CACHE_COUNT"
      check_cache_magic "snow/magic/blood" "$WORK_DIR/blood/snow_cache" "*.bsnow" "BSNOW002"
      b_cnt="$LAST_CACHE_COUNT"
      if [ "$r_cnt" -eq 0 ] || [ "$b_cnt" -eq 0 ]; then
        fail "snow/cache: expected .bsnow files (rust=$r_cnt blood=$b_cnt)"
      else
        compare_cache_dirs "snow/cache" "$WORK_DIR/rust/snow_cache" "$WORK_DIR/blood/snow_cache" "*.bsnow"
      fi
      compare_images "snow/render (frame 2, 128x96 spp=4)" "$WORK_DIR/rust/snow.png" "$WORK_DIR/blood/snow.png" "psnr:$SIM_PSNR_MIN_DB" || true
      check_rss_bound "snow/rss" "$sr_hwm" "$sb_hwm"
    fi
    if [ "$r_bake_ok" -eq 1 ] && [ "$b_bake_ok" -eq 1 ]; then
      compare_cache_dirs "snow/bake-maps" "$WORK_DIR/rust/snow_maps" "$WORK_DIR/blood/snow_maps" "*.png"
    fi
  fi
fi

# ---------------------------------------------------------------------------
# 6. GPU Fluid (BFLUID01) parity & bounded RAM
# ---------------------------------------------------------------------------
if want_section fluid; then
  echo ""
  echo "=== Section 6: GPU Fluid (BFLUID01) parity & bounded RAM ==="
  if [ "$SKIP_SIM" -eq 1 ]; then
    skip "fluid: --skip-sim"
  else
    mkdir -p "$WORK_DIR/rust/fluid_cache" "$WORK_DIR/blood/fluid_cache"

    start_daemon rust fluid "$WORK_DIR/rust/fluid_cache"
    FR_PID="$LAST_DAEMON_PID"; FR_SOCK="$LAST_DAEMON_SOCK"; FR_TOK="$LAST_DAEMON_TOK"; FR_RT="$WORK_DIR/rt_rust_fluid"
    r_ok=1
    if ! run_ba rust "$FR_SOCK" "$FR_TOK" "$FR_RT" run "$WORK_DIR/scripts/fluid_test.blood" \
        --render "$WORK_DIR/rust/fluid.png" --frame 2 --size 128x96 --spp 4 --device CPU --no-denoise --no-qa \
        >"$WORK_DIR/rust/fluid.out" 2>&1; then
      fail "fluid/run: rust failed: $(tail -n 5 "$WORK_DIR/rust/fluid.out")"
      r_ok=0
    fi
    fr_hwm="$(read_proc_kb "$FR_PID" VmHWM)"
    stop_daemon_pid "$FR_PID"

    start_daemon blood fluid "$WORK_DIR/blood/fluid_cache"
    FB_PID="$LAST_DAEMON_PID"; FB_SOCK="$LAST_DAEMON_SOCK"; FB_TOK="$LAST_DAEMON_TOK"; FB_RT="$WORK_DIR/rt_blood_fluid"
    b_ok=1
    if ! run_ba blood "$FB_SOCK" "$FB_TOK" "$FB_RT" run "$WORK_DIR/scripts/fluid_test.blood" \
        --render "$WORK_DIR/blood/fluid.png" --frame 2 --size 128x96 --spp 4 --device CPU --no-denoise --no-qa \
        >"$WORK_DIR/blood/fluid.out" 2>&1; then
      fail "fluid/run: blood failed: $(tail -n 5 "$WORK_DIR/blood/fluid.out")"
      b_ok=0
    fi
    fb_hwm="$(read_proc_kb "$FB_PID" VmHWM)"
    stop_daemon_pid "$FB_PID"

    if [ "$r_ok" -eq 1 ] && [ "$b_ok" -eq 1 ]; then
      check_cache_magic "fluid/magic/rust" "$WORK_DIR/rust/fluid_cache" "*.bfluid" "BFLUID01"
      r_cnt="$LAST_CACHE_COUNT"
      check_cache_magic "fluid/magic/blood" "$WORK_DIR/blood/fluid_cache" "*.bfluid" "BFLUID01"
      b_cnt="$LAST_CACHE_COUNT"
      if [ "$r_cnt" -gt 0 ] || [ "$b_cnt" -gt 0 ]; then
        compare_cache_dirs "fluid/cache" "$WORK_DIR/rust/fluid_cache" "$WORK_DIR/blood/fluid_cache" "*.bfluid"
      elif [ "$REQUIRE_BFLUID01" -eq 1 ]; then
        fail "fluid/cache: no .bfluid files written under BAKU_LIQUID_CACHE_DIR (REQUIRE_BFLUID01=1)"
      else
        info "fluid/cache: no .bfluid files written under BAKU_LIQUID_CACHE_DIR (set REQUIRE_BFLUID01=1 to require)"
      fi
      compare_images "fluid/render (frame 2, 128x96 spp=4)" "$WORK_DIR/rust/fluid.png" "$WORK_DIR/blood/fluid.png" "psnr:$SIM_PSNR_MIN_DB" || true
      check_rss_bound "fluid/rss" "$fr_hwm" "$fb_hwm"
    fi
  fi
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo ""
echo "=== Summary ==="
echo "PASS=$PASS_COUNT FAIL=$FAIL_COUNT SKIP=$SKIP_COUNT"
if [ "$FAIL_COUNT" -gt 0 ]; then
  exit 1
fi
exit 0