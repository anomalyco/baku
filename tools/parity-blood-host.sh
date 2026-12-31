#!/usr/bin/env bash
# Head-to-head parity harness: pure-Blood (ba + ba-daemon + libba_ffi) vs Rust (ba + ba-daemon).
# Pure bash + pure Blood (zero Python, zero JS, zero new JSON).
# Supports Linux x86-64 and macOS arm64 (including bash 3.2).

set -u
set -o pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OS=$(uname -s)

case "$OS" in
    Linux)
        LIB_EXT="so"
        ;;
    Darwin)
        LIB_EXT="dylib"
        ;;
    *)
        echo "ERROR: unsupported OS: $OS (expected Linux or Darwin)" >&2
        exit 2
        ;;
esac

RUST_BA="${RUST_BA:-$ROOT/target/release/ba}"
RUST_DAEMON="${RUST_DAEMON:-$ROOT/target/release/ba-daemon}"
BLOOD_BA="${BLOOD_BA:-$ROOT/dist/blood-host/bin/ba}"
BLOOD_DAEMON="${BLOOD_DAEMON:-$ROOT/dist/blood-host/bin/ba-daemon}"
BLOOD_LIB="${BLOOD_LIB:-$ROOT/dist/blood-host/lib/libba_ffi.$LIB_EXT}"
BASE_COMMIT="${BASE_COMMIT:-13eff2ad}"
WARM_COMPILE_MAX_MS="${WARM_COMPILE_MAX_MS:-0.5}"
KEEP_TMP="${KEEP_TMP:-0}"

detect_blood_bin() {
    if [ -n "${BLOOD_BIN:-}" ]; then
        printf '%s\n' "$BLOOD_BIN"
        return 0
    fi
    if [ "$OS" = "Linux" ] && [ -x "/home/kmdr/.local/share/blood-0.0.28/blood" ]; then
        printf '%s\n' "/home/kmdr/.local/share/blood-0.0.28/blood"
        return 0
    fi
    if [ "$OS" = "Darwin" ] && [ -x "/Users/kmdr/.local/share/blood-0.0.28/blood" ]; then
        printf '%s\n' "/Users/kmdr/.local/share/blood-0.0.28/blood"
        return 0
    fi
    if [ -n "${HOME:-}" ] && [ -x "$HOME/.local/share/blood-0.0.28/blood" ]; then
        printf '%s\n' "$HOME/.local/share/blood-0.0.28/blood"
        return 0
    fi
    command -v blood 2>/dev/null || true
}

BLOOD_BIN=$(detect_blood_bin)

# ---------------------------------------------------------------------------
# Scoreboard & output helpers
# ---------------------------------------------------------------------------

PASS_COUNT=0
FAIL_COUNT=0
SKIP_COUNT=0
FAIL_LIST=""
DAEMON_PIDS=""

section() {
    printf '\n======================================================================\n'
    printf 'SECTION %s\n' "$1"
    printf '======================================================================\n'
}

pass() {
    PASS_COUNT=$((PASS_COUNT + 1))
    printf '  [PASS] %s\n' "$1"
}

fail() {
    FAIL_COUNT=$((FAIL_COUNT + 1))
    printf '  [FAIL] %s\n' "$1"
    if [ $# -ge 2 ] && [ -n "$2" ]; then
        printf '         %s\n' "$2"
    fi
    FAIL_LIST="${FAIL_LIST}  - $1
"
}

skip() {
    SKIP_COUNT=$((SKIP_COUNT + 1))
    printf '  [SKIP] %s\n' "$1"
}

info() {
    printf '  [INFO] %s\n' "$1"
}

# Short /tmp prefix so AF_UNIX socket paths stay well under macOS 103-byte limit.
WORK=$(mktemp -d /tmp/ba-par.XXXXXX)
CFG_DIR="$WORK/cfg"
mkdir -p "$CFG_DIR"

stop_pid() {
    local pid="$1"
    if [ -z "$pid" ]; then
        return 0
    fi
    if kill -0 "$pid" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
        local i=0
        while [ "$i" -lt 30 ]; do
            if ! kill -0 "$pid" 2>/dev/null; then
                break
            fi
            sleep 0.1
            i=$((i + 1))
        done
        if kill -0 "$pid" 2>/dev/null; then
            kill -KILL "$pid" 2>/dev/null || true
        fi
        wait "$pid" 2>/dev/null || true
    fi
}

cleanup() {
    local pid
    for pid in $DAEMON_PIDS; do
        stop_pid "$pid"
    done
    if [ "$KEEP_TMP" = "1" ]; then
        printf '\n[INFO] Keeping temp dir: %s\n' "$WORK"
    else
        rm -rf "$WORK"
    fi
}
trap cleanup EXIT INT TERM

# ---------------------------------------------------------------------------
# Portable OS helpers (Linux + macOS, zero Python/JS)
# ---------------------------------------------------------------------------

file_size() {
    if [ "$OS" = "Darwin" ]; then
        stat -f%z "$1"
    else
        stat -c%s "$1"
    fi
}

file_mode() {
    local raw
    if [ "$OS" = "Darwin" ]; then
        raw=$(stat -f%Lp "$1")
    else
        raw=$(stat -c%a "$1")
    fi
    printf '%04d\n' "$raw"
}

strip_copy() {
    local src="$1"
    local dst="$2"
    cp "$src" "$dst"
    chmod u+w "$dst"
    if [ "$OS" = "Darwin" ]; then
        strip -x "$dst" >/dev/null 2>&1
    else
        strip --strip-unneeded "$dst" >/dev/null 2>&1
    fi
}

fmt_mib() {
    awk -v b="$1" 'BEGIN { printf "%.2f", b / 1048576.0 }'
}

fmt_pct() {
    awk -v s="$1" -v b="$2" 'BEGIN { if (b == 0) printf "0.00"; else printf "%.2f", (s * 100.0) / b }'
}

dyn_deps() {
    if [ "$OS" = "Darwin" ]; then
        otool -L "$1"
    else
        ldd "$1"
    fi
}

has_exported_sym() {
    local file="$1"
    local sym="$2"
    # Avoid grep -q in a pipeline under set -o pipefail (SIGPIPE on nm -> exit 141).
    if [ "$OS" = "Darwin" ]; then
        nm -gU "$file" 2>/dev/null | grep -E "(^|[[:space:]])_?${sym}$" >/dev/null
    else
        nm -D --defined-only "$file" 2>/dev/null | grep -E "(^|[[:space:]])${sym}(@@.*)?$" >/dev/null
    fi
}

has_any_sym() {
    local file="$1"
    local sym="$2"
    if [ "$OS" = "Darwin" ]; then
        { nm -g "$file" 2>/dev/null; nm "$file" 2>/dev/null; } | grep -E "(^|[[:space:]])_?${sym}$" >/dev/null
    else
        { nm -D "$file" 2>/dev/null; nm "$file" 2>/dev/null; } | grep -E "(^|[[:space:]])${sym}(@.*)?$" >/dev/null
    fi
}

lib_soname_or_id() {
    local file="$1"
    if [ "$OS" = "Darwin" ]; then
        otool -D "$file" 2>/dev/null | sed -n '2p' | tr -d '[:space:]'
    else
        readelf -d "$file" 2>/dev/null | awk '/\(SONAME\)/ { sub(/.*\[/, ""); sub(/\].*/, ""); print; exit }'
    fi
}

# Extract simple scalar fields from CLI output (compact or pretty) without jq/python.
extract_str_field() {
    local file="$1"
    local key="$2"
    tr '\n' ' ' < "$file" | sed -n "s/.*\"${key}\"[[:space:]]*:[[:space:]]*\"\([^\"]*\)\".*/\1/p" | head -n 1
}

extract_raw_field() {
    local file="$1"
    local key="$2"
    tr '\n' ' ' < "$file" | sed -n "s/.*\"${key}\"[[:space:]]*:[[:space:]]*\([A-Za-z0-9.+-]*\).*/\1/p" | head -n 1
}

kv_get() {
    local file="$1"
    local key="$2"
    sed -n "s/^${key}=//p" "$file" | head -n 1
}

# Normalize volatile daemon fields (PIDs, timestamps, socket/runtime paths, durations).
normalize_daemon_out() {
    local rt="$1"
    local sock="$2"
    sed -E \
        -e "s|${sock}|<SOCK>|g" \
        -e "s|${rt}|<RT>|g" \
        -e 's/"pid"[[:space:]]*:[[:space:]]*[0-9]+/"pid":0/g' \
        -e 's/"worker_pid"[[:space:]]*:[[:space:]]*[0-9]+/"worker_pid":0/g' \
        -e 's/"producer_generation"[[:space:]]*:[[:space:]]*[0-9]+/"producer_generation":0/g' \
        -e 's/"uptime(_seconds|_secs|_ms|_s)?"[[:space:]]*:[[:space:]]*[0-9.]+/"uptime":0/g' \
        -e 's/"idle(_seconds|_secs|_ms|_s)?"[[:space:]]*:[[:space:]]*[0-9.]+/"idle":0/g' \
        -e 's/"started_at"[[:space:]]*:[[:space:]]*"[^"]*"/"started_at":"<TS>"/g' \
        -e 's/"started_at"[[:space:]]*:[[:space:]]*[0-9.]+/"started_at":0/g' \
        -e 's/"last_activity[^"]*"[[:space:]]*:[[:space:]]*[0-9.]+/"last_activity":0/g' \
        -e 's/"elapsed(_ms)?"[[:space:]]*:[[:space:]]*[0-9.]+/"elapsed_ms":0/g' \
        -e 's/"rss(_bytes|_mb)?"[[:space:]]*:[[:space:]]*[0-9.]+/"rss":0/g' \
        -e 's/"timestamp[^"]*"[[:space:]]*:[[:space:]]*"[^"]*"/"timestamp":"<TS>"/g' \
        -e 's/"timestamp[^"]*"[[:space:]]*:[[:space:]]*[0-9.]+/"timestamp":0/g'
}

# Synthesize a valid 48 kHz mono 16-bit PCM WAV (4800 samples = 0.1 s, 9600 data bytes).
# Uses POSIX octal escapes only (no \x, no Python).
write_wav_48k() {
    local dst="$1"
    {
        # "RIFF" + chunk_size 9636 (0x000025a4 = \244\045\000\000) + "WAVE"
        printf 'RIFF\244\045\000\000WAVE'
        # "fmt " + 16 + PCM(1) + mono(1) + 48000(0xbb80=\200\273) + 96000(0x17700=\000\167\001) + align(2) + bits(16)
        printf 'fmt \020\000\000\000\001\000\001\000\200\273\000\000\000\167\001\000\002\000\020\000'
        # "data" + 9600 (0x00002580 = \200\045\000\000)
        printf 'data\200\045\000\000'
        dd if=/dev/zero bs=9600 count=1 2>/dev/null
    } > "$dst"
}

wait_for_ready() {
    local pid="$1"
    local log="$2"
    local sock="$3"
    local timeout_tenths="${4:-100}"
    local i=0
    while [ "$i" -lt "$timeout_tenths" ]; do
        if ! kill -0 "$pid" 2>/dev/null; then
            return 1
        fi
        if [ -S "$sock" ] && grep -Fq "READY $sock" "$log" 2>/dev/null; then
            return 0
        fi
        sleep 0.1
        i=$((i + 1))
    done
    return 1
}

wait_for_exit() {
    local pid="$1"
    local timeout_tenths="${2:-100}"
    local i=0
    while [ "$i" -lt "$timeout_tenths" ]; do
        if ! kill -0 "$pid" 2>/dev/null; then
            return 0
        fi
        sleep 0.1
        i=$((i + 1))
    done
    return 1
}

# ---------------------------------------------------------------------------
# Preflight checks
# ---------------------------------------------------------------------------

printf 'Baku Blood-Host Parity Harness (%s / %s)\n' "$OS" "$(uname -m)"
printf '  ROOT         = %s\n' "$ROOT"
printf '  RUST_BA      = %s\n' "$RUST_BA"
printf '  RUST_DAEMON  = %s\n' "$RUST_DAEMON"
printf '  BLOOD_BA     = %s\n' "$BLOOD_BA"
printf '  BLOOD_DAEMON = %s\n' "$BLOOD_DAEMON"
printf '  BLOOD_LIB    = %s\n' "$BLOOD_LIB"
printf '  BLOOD_BIN    = %s\n' "${BLOOD_BIN:-<not found>}"

MISSING=0
for f in "$RUST_BA" "$RUST_DAEMON" "$BLOOD_BA" "$BLOOD_DAEMON"; do
    if [ ! -x "$f" ]; then
        printf 'ERROR: missing executable: %s\n' "$f" >&2
        MISSING=1
    fi
done
if [ ! -f "$BLOOD_LIB" ]; then
    printf 'ERROR: missing shared library: %s\n' "$BLOOD_LIB" >&2
    MISSING=1
fi
if [ -z "$BLOOD_BIN" ] || [ ! -x "$BLOOD_BIN" ]; then
    printf 'ERROR: missing blood compiler (set BLOOD_BIN)\n' >&2
    MISSING=1
fi
if [ "$MISSING" -ne 0 ]; then
    exit 2
fi

BLOOD_BIN_DIR=$(cd "$(dirname "$BLOOD_BIN")" && pwd)
export PATH="$BLOOD_BIN_DIR:$PATH"
export XDG_CONFIG_HOME="$CFG_DIR"
export BAKU_GPU="0"
unset BAKU_TOKEN BAKU_SESSION BAKU_RUNTIME_DIR BAKU_CONFIG

# ---------------------------------------------------------------------------
# 1. Binary Size & Linking Proof
# ---------------------------------------------------------------------------
section "1: Binary Size & Linking Proof"

mkdir -p "$WORK/strip"
R_BA_U=$(file_size "$RUST_BA")
R_DM_U=$(file_size "$RUST_DAEMON")
R_TOT_U=$((R_BA_U + R_DM_U))

B_BA_U=$(file_size "$BLOOD_BA")
B_DM_U=$(file_size "$BLOOD_DAEMON")
B_LIB_U=$(file_size "$BLOOD_LIB")
B_TOT_U=$((B_BA_U + B_DM_U + B_LIB_U))

SAV_U=$((R_TOT_U - B_TOT_U))

strip_ok=1
strip_copy "$RUST_BA" "$WORK/strip/rust-ba" || strip_ok=0
strip_copy "$RUST_DAEMON" "$WORK/strip/rust-ba-daemon" || strip_ok=0
strip_copy "$BLOOD_BA" "$WORK/strip/blood-ba" || strip_ok=0
strip_copy "$BLOOD_DAEMON" "$WORK/strip/blood-ba-daemon" || strip_ok=0
strip_copy "$BLOOD_LIB" "$WORK/strip/libba_ffi.$LIB_EXT" || strip_ok=0

R_BA_S=$(file_size "$WORK/strip/rust-ba")
R_DM_S=$(file_size "$WORK/strip/rust-ba-daemon")
R_TOT_S=$((R_BA_S + R_DM_S))

B_BA_S=$(file_size "$WORK/strip/blood-ba")
B_DM_S=$(file_size "$WORK/strip/blood-ba-daemon")
B_LIB_S=$(file_size "$WORK/strip/libba_ffi.$LIB_EXT")
B_TOT_S=$((B_BA_S + B_DM_S + B_LIB_S))

SAV_S=$((R_TOT_S - B_TOT_S))

printf '  %-24s %14s %10s %14s %10s\n' "Artifact" "Unstripped(B)" "MiB" "Stripped(B)" "MiB"
printf '  %-24s %14d %10s %14d %10s\n' "Rust ba" "$R_BA_U" "$(fmt_mib "$R_BA_U")" "$R_BA_S" "$(fmt_mib "$R_BA_S")"
printf '  %-24s %14d %10s %14d %10s\n' "Rust ba-daemon" "$R_DM_U" "$(fmt_mib "$R_DM_U")" "$R_DM_S" "$(fmt_mib "$R_DM_S")"
printf '  %-24s %14d %10s %14d %10s\n' "TOTAL Rust" "$R_TOT_U" "$(fmt_mib "$R_TOT_U")" "$R_TOT_S" "$(fmt_mib "$R_TOT_S")"
printf '  %-24s %14d %10s %14d %10s\n' "Blood ba" "$B_BA_U" "$(fmt_mib "$B_BA_U")" "$B_BA_S" "$(fmt_mib "$B_BA_S")"
printf '  %-24s %14d %10s %14d %10s\n' "Blood ba-daemon" "$B_DM_U" "$(fmt_mib "$B_DM_U")" "$B_DM_S" "$(fmt_mib "$B_DM_S")"
printf '  %-24s %14d %10s %14d %10s\n' "libba_ffi.$LIB_EXT" "$B_LIB_U" "$(fmt_mib "$B_LIB_U")" "$B_LIB_S" "$(fmt_mib "$B_LIB_S")"
printf '  %-24s %14d %10s %14d %10s\n' "TOTAL Blood" "$B_TOT_U" "$(fmt_mib "$B_TOT_U")" "$B_TOT_S" "$(fmt_mib "$B_TOT_S")"
printf '  Savings (unstripped): %d bytes (%s MiB, %s%%)\n' "$SAV_U" "$(fmt_mib "$SAV_U")" "$(fmt_pct "$SAV_U" "$R_TOT_U")"
printf '  Savings (stripped):   %d bytes (%s MiB, %s%%)\n' "$SAV_S" "$(fmt_mib "$SAV_S")" "$(fmt_pct "$SAV_S" "$R_TOT_S")"

if [ "$strip_ok" -eq 1 ]; then
    pass "measured unstripped and stripped sizes on temp copies"
else
    fail "strip on one or more temp copies failed"
fi

if [ "$B_TOT_S" -lt "$R_TOT_S" ]; then
    pass "stripped Blood total is smaller than stripped Rust total (${SAV_S} B saved, $(fmt_pct "$SAV_S" "$R_TOT_S")%)"
else
    fail "stripped Blood total is not smaller than stripped Rust total" "blood=$B_TOT_S rust=$R_TOT_S"
fi

for pair in "BLOOD_BA:$BLOOD_BA" "BLOOD_DAEMON:$BLOOD_DAEMON"; do
    label="${pair%%:*}"
    bin="${pair#*:}"
    deps=$(dyn_deps "$bin" 2>&1 || true)
    if printf '%s\n' "$deps" | grep -Fq "libba_ffi.$LIB_EXT"; then
        if [ "$OS" = "Linux" ] && printf '%s\n' "$deps" | grep -F "libba_ffi.$LIB_EXT" | grep -Fq "not found"; then
            fail "$label references libba_ffi.$LIB_EXT but ldd reports 'not found'"
        else
            pass "$label dynamically links libba_ffi.$LIB_EXT"
        fi
    else
        fail "$label does not dynamically link libba_ffi.$LIB_EXT"
    fi
done

for sym in \
    ba_scene_new \
    ba_scene_set_render_engine \
    ba_host_arg_count \
    ba_eng_out_len \
    ba_eng_out_copy \
    ba_eng_err_len \
    ba_eng_err_copy \
    ba_eng_new \
    ba_eng_free \
    ba_eng_exec_cmd \
    ba_eng_exec_job \
    ba_eng_exec_bku1 \
    ba_eng_exec_bku2 \
    ba_eng_observe \
    ba_eng_run_blood \
    ba_eng_tick \
    ba_eng_checkpoint \
    ba_eng_install_hooks \
    ba_eng_install_cp_hook \
    ba_eng_install_data_hook \
    ba_eng_cancel_render \
    ba_eng_runtime \
    ba_eng_render_worker
do
    if has_exported_sym "$BLOOD_LIB" "$sym"; then
        pass "libba_ffi exports $sym"
    else
        fail "libba_ffi missing export $sym"
    fi
done

if [ "$OS" = "Darwin" ]; then
    OLD_BRIDGE_SYMS=$(nm -gU "$BLOOD_LIB" 2>/dev/null | grep -E '(^|[[:space:]])_?ba_bridge_daemon_' || true)
else
    OLD_BRIDGE_SYMS=$(nm -D --defined-only "$BLOOD_LIB" 2>/dev/null | grep -E '(^|[[:space:]])ba_bridge_daemon_' || true)
fi
if [ -z "$OLD_BRIDGE_SYMS" ]; then
    pass "libba_ffi exports zero legacy ba_bridge_daemon_* symbols"
else
    fail "libba_ffi still exports legacy ba_bridge_daemon_* symbols" "$(printf '%s' "$OLD_BRIDGE_SYMS" | tr '\n' ' ')"
fi

GOT_ID=$(lib_soname_or_id "$BLOOD_LIB")
if [ "$OS" = "Darwin" ]; then
    WANT_ID="@rpath/libba_ffi.dylib"
    ID_LABEL="install_name"
else
    WANT_ID="libba_ffi.so"
    ID_LABEL="SONAME"
fi
if [ "$GOT_ID" = "$WANT_ID" ]; then
    pass "libba_ffi $ID_LABEL = $WANT_ID"
else
    fail "libba_ffi $ID_LABEL mismatch" "got='${GOT_ID}' want='${WANT_ID}'"
fi

# ---------------------------------------------------------------------------
# 2. CLI Parity (Blood ba vs Rust ba, exact stdout + exit code)
# ---------------------------------------------------------------------------
section "2: CLI Parity (exact stdout + exit code)"

mkdir -p "$WORK/cli-r" "$WORK/cli-b" "$WORK/cli-out"
CLI_IDX=0

check_cli_exact() {
    local label="$1"
    local rbin="$2"
    local bbin="$3"
    shift 3
    CLI_IDX=$((CLI_IDX + 1))
    local ro="$WORK/cli-out/${CLI_IDX}.r.out"
    local re="$WORK/cli-out/${CLI_IDX}.r.err"
    local bo="$WORK/cli-out/${CLI_IDX}.b.out"
    local be="$WORK/cli-out/${CLI_IDX}.b.err"
    local rc_r=0
    local rc_b=0

    BAKU_RUNTIME_DIR="$WORK/cli-r" "$rbin" "$@" >"$ro" 2>"$re" || rc_r=$?
    BAKU_RUNTIME_DIR="$WORK/cli-b" "$bbin" "$@" >"$bo" 2>"$be" || rc_b=$?

    if [ "$rc_r" -eq "$rc_b" ] && cmp -s "$ro" "$bo"; then
        pass "cli parity: $label (exit=$rc_b)"
    else
        local detail="exit rust=$rc_r blood=$rc_b"
        if ! cmp -s "$ro" "$bo"; then
            detail="$detail; stdout differs (first diff: $(diff -u "$ro" "$bo" | head -n 12 | tr '\n' ' '))"
        fi
        fail "cli parity: $label" "$detail"
    fi
}

check_cli_exact "ba --version" "$RUST_BA" "$BLOOD_BA" --version
check_cli_exact "ba -V" "$RUST_BA" "$BLOOD_BA" -V
check_cli_exact "ba --help" "$RUST_BA" "$BLOOD_BA" --help
check_cli_exact "ba -h" "$RUST_BA" "$BLOOD_BA" -h
check_cli_exact "ba guide" "$RUST_BA" "$BLOOD_BA" guide
check_cli_exact "ba guide run" "$RUST_BA" "$BLOOD_BA" guide run
check_cli_exact "ba guide blood" "$RUST_BA" "$BLOOD_BA" guide blood
check_cli_exact "ba guide edit" "$RUST_BA" "$BLOOD_BA" guide edit
check_cli_exact "ba guide bake" "$RUST_BA" "$BLOOD_BA" guide bake
check_cli_exact "ba commands" "$RUST_BA" "$BLOOD_BA" commands
check_cli_exact "ba describe session.info" "$RUST_BA" "$BLOOD_BA" describe session.info
check_cli_exact "ba describe program.run" "$RUST_BA" "$BLOOD_BA" describe program.run
check_cli_exact "ba search render" "$RUST_BA" "$BLOOD_BA" search render
check_cli_exact "ba edit --help" "$RUST_BA" "$BLOOD_BA" edit --help
check_cli_exact "ba edit export --help" "$RUST_BA" "$BLOOD_BA" edit export --help
check_cli_exact "ba edit help export" "$RUST_BA" "$BLOOD_BA" edit help export
check_cli_exact "ba edit help conform" "$RUST_BA" "$BLOOD_BA" edit help conform
check_cli_exact "ba bake --help" "$RUST_BA" "$BLOOD_BA" bake --help
check_cli_exact "ba lint --help" "$RUST_BA" "$BLOOD_BA" lint --help
check_cli_exact "ba-daemon --help" "$RUST_DAEMON" "$BLOOD_DAEMON" --help
check_cli_exact "ba-daemon -h" "$RUST_DAEMON" "$BLOOD_DAEMON" -h

# --native-strict daemon status: both must refuse with FallbackRequired and same exit code.
rc_r=0; rc_b=0
BAKU_RUNTIME_DIR="$WORK/cli-r" "$RUST_BA" --native-strict daemon status >"$WORK/cli-out/ns.r.out" 2>"$WORK/cli-out/ns.r.err" || rc_r=$?
BAKU_RUNTIME_DIR="$WORK/cli-b" "$BLOOD_BA" --native-strict daemon status >"$WORK/cli-out/ns.b.out" 2>"$WORK/cli-out/ns.b.err" || rc_b=$?
if [ "$rc_r" -ne 0 ] && [ "$rc_r" -eq "$rc_b" ] \
    && grep -Fq "FallbackRequired" "$WORK/cli-out/ns.r.out" "$WORK/cli-out/ns.r.err" \
    && grep -Fq "FallbackRequired" "$WORK/cli-out/ns.b.out" "$WORK/cli-out/ns.b.err"; then
    pass "cli parity: --native-strict daemon status refuses with FallbackRequired (exit=$rc_b)"
else
    fail "cli parity: --native-strict daemon status" "exit rust=$rc_r blood=$rc_b"
fi

# ---------------------------------------------------------------------------
# 3. Daemon Lifecycle, Auth & Idle Shutdown
# ---------------------------------------------------------------------------
section "3: Daemon Lifecycle, Auth & Idle Shutdown"

TOK="parity-secret-token-42"
SESS="parity"
RT_B="$WORK/rt-b"
RT_R="$WORK/rt-r"
mkdir -p "$RT_B" "$RT_R" "$WORK/dm-out"
B_SOCK="$RT_B/d.sock"
R_SOCK="$RT_R/d.sock"

BAKU_RUNTIME_DIR="$RT_B" "$BLOOD_DAEMON" \
    --socket "$B_SOCK" --session "$SESS" --token "$TOK" --no-gpu --idle-shutdown 0 \
    >"$WORK/dm-out/b.log" 2>"$WORK/dm-out/b.err" &
B_PID=$!
DAEMON_PIDS="$DAEMON_PIDS $B_PID"

BAKU_RUNTIME_DIR="$RT_R" "$RUST_DAEMON" \
    --socket "$R_SOCK" --session "$SESS" --token "$TOK" --no-gpu --idle-shutdown 0 \
    >"$WORK/dm-out/r.log" 2>"$WORK/dm-out/r.err" &
R_PID=$!
DAEMON_PIDS="$DAEMON_PIDS $R_PID"

B_READY=0
R_READY=0
if wait_for_ready "$B_PID" "$WORK/dm-out/b.log" "$B_SOCK" 100; then
    B_READY=1
    pass "Blood ba-daemon printed READY $B_SOCK"
    B_MODE=$(file_mode "$B_SOCK")
    if [ "$B_MODE" = "0600" ]; then
        pass "Blood ba-daemon socket mode is 0600"
    else
        fail "Blood ba-daemon socket mode is not 0600" "got=$B_MODE"
    fi
else
    fail "Blood ba-daemon failed to become READY" "stderr=$(head -n 5 "$WORK/dm-out/b.err" | tr '\n' ' ')"
fi

if wait_for_ready "$R_PID" "$WORK/dm-out/r.log" "$R_SOCK" 100; then
    R_READY=1
    pass "Rust ba-daemon printed READY $R_SOCK"
else
    fail "Rust ba-daemon failed to become READY" "stderr=$(head -n 5 "$WORK/dm-out/r.err" | tr '\n' ' ')"
fi

run_b() {
    BAKU_RUNTIME_DIR="$RT_B" "$BLOOD_BA" --runtime-dir "$RT_B" --socket "$B_SOCK" --session "$SESS" --token "$TOK" --no-start "$@"
}

run_r() {
    BAKU_RUNTIME_DIR="$RT_R" "$RUST_BA" --runtime-dir "$RT_R" --socket "$R_SOCK" --session "$SESS" --token "$TOK" --no-start "$@"
}

if [ "$B_READY" -eq 1 ] && [ "$R_READY" -eq 1 ]; then
    for cmd_spec in "status" "session.info" "session.ping" "daemon status" "daemon list"; do
        tag=$(printf '%s' "$cmd_spec" | tr ' .' '__')
        rc_r=0; rc_b=0
        # shellcheck disable=SC2086
        run_r $cmd_spec >"$WORK/dm-out/${tag}.r.out" 2>"$WORK/dm-out/${tag}.r.err" || rc_r=$?
        # shellcheck disable=SC2086
        run_b $cmd_spec >"$WORK/dm-out/${tag}.b.out" 2>"$WORK/dm-out/${tag}.b.err" || rc_b=$?
        normalize_daemon_out "$RT_R" "$R_SOCK" <"$WORK/dm-out/${tag}.r.out" >"$WORK/dm-out/${tag}.r.norm"
        normalize_daemon_out "$RT_B" "$B_SOCK" <"$WORK/dm-out/${tag}.b.out" >"$WORK/dm-out/${tag}.b.norm"
        if [ "$rc_r" -eq "$rc_b" ] && cmp -s "$WORK/dm-out/${tag}.r.norm" "$WORK/dm-out/${tag}.b.norm"; then
            pass "daemon parity: $cmd_spec (exit=$rc_b)"
        elif [ "$rc_r" -eq "$rc_b" ] && [ "$rc_b" -eq 0 ]; then
            fail "daemon parity: $cmd_spec normalized stdout differs" "$(diff -u "$WORK/dm-out/${tag}.r.norm" "$WORK/dm-out/${tag}.b.norm" | head -n 10 | tr '\n' ' ')"
        else
            fail "daemon parity: $cmd_spec exit mismatch" "rust=$rc_r blood=$rc_b"
        fi
    done

    # Wrong token rejection -> AUTH_ERROR
    rc_r=0; rc_b=0
    BAKU_RUNTIME_DIR="$RT_R" "$RUST_BA" --socket "$R_SOCK" --session "$SESS" --token "wrong-token" --no-start session.ping \
        >"$WORK/dm-out/auth.r.out" 2>"$WORK/dm-out/auth.r.err" || rc_r=$?
    BAKU_RUNTIME_DIR="$RT_B" "$BLOOD_BA" --socket "$B_SOCK" --session "$SESS" --token "wrong-token" --no-start session.ping \
        >"$WORK/dm-out/auth.b.out" 2>"$WORK/dm-out/auth.b.err" || rc_b=$?
    if [ "$rc_b" -ne 0 ] && [ "$rc_b" -eq "$rc_r" ] \
        && grep -Fq "AUTH_ERROR" "$WORK/dm-out/auth.b.out" "$WORK/dm-out/auth.b.err"; then
        pass "Blood ba-daemon rejects wrong token with AUTH_ERROR (exit=$rc_b)"
    else
        fail "Blood ba-daemon wrong-token rejection" "exit rust=$rc_r blood=$rc_b"
    fi
else
    fail "skipping daemon RPC comparisons because a daemon failed to start"
fi

# Idle shutdown (2s) cleanly exits and removes socket file
RT_IDLE="$WORK/rt-i"
mkdir -p "$RT_IDLE"
I_SOCK="$RT_IDLE/i.sock"
BAKU_RUNTIME_DIR="$RT_IDLE" "$BLOOD_DAEMON" \
    --socket "$I_SOCK" --session "idle" --token "$TOK" --no-gpu --idle-shutdown 2 \
    >"$WORK/dm-out/idle.log" 2>"$WORK/dm-out/idle.err" &
I_PID=$!
DAEMON_PIDS="$DAEMON_PIDS $I_PID"
if wait_for_ready "$I_PID" "$WORK/dm-out/idle.log" "$I_SOCK" 100; then
    if wait_for_exit "$I_PID" 120; then
        i_rc=0
        wait "$I_PID" 2>/dev/null || i_rc=$?
        if [ "$i_rc" -eq 0 ] && [ ! -e "$I_SOCK" ]; then
            pass "Blood ba-daemon --idle-shutdown 2 exited cleanly (0) and removed socket"
        else
            fail "Blood ba-daemon --idle-shutdown 2 cleanup" "exit=$i_rc socket_exists=$([ -e "$I_SOCK" ] && echo yes || echo no)"
        fi
    else
        fail "Blood ba-daemon --idle-shutdown 2 did not exit within 12s"
        stop_pid "$I_PID"
    fi
else
    fail "Blood ba-daemon (idle test) failed to become READY"
fi

# SIGTERM cleanly exits and removes socket file
RT_TERM="$WORK/rt-t"
mkdir -p "$RT_TERM"
T_SOCK="$RT_TERM/t.sock"
BAKU_RUNTIME_DIR="$RT_TERM" "$BLOOD_DAEMON" \
    --socket "$T_SOCK" --session "term" --token "$TOK" --no-gpu --idle-shutdown 0 \
    >"$WORK/dm-out/term.log" 2>"$WORK/dm-out/term.err" &
T_PID=$!
DAEMON_PIDS="$DAEMON_PIDS $T_PID"
if wait_for_ready "$T_PID" "$WORK/dm-out/term.log" "$T_SOCK" 100; then
    kill -TERM "$T_PID" 2>/dev/null || true
    if wait_for_exit "$T_PID" 100; then
        t_rc=0
        wait "$T_PID" 2>/dev/null || t_rc=$?
        if [ ! -e "$T_SOCK" ]; then
            pass "Blood ba-daemon SIGTERM exited (rc=$t_rc) and removed socket"
        else
            fail "Blood ba-daemon SIGTERM left socket behind" "rc=$t_rc path=$T_SOCK"
        fi
    else
        fail "Blood ba-daemon did not exit within 10s after SIGTERM"
        stop_pid "$T_PID"
    fi
else
    fail "Blood ba-daemon (SIGTERM test) failed to become READY"
fi

# ---------------------------------------------------------------------------
# 4. Trampoline-Free `ba run *.blood` Parity & Latency
# ---------------------------------------------------------------------------
section "4: Trampoline-Free ba run *.blood Parity & Latency"

mkdir -p "$WORK/sc/single" "$WORK/sc/multi" "$WORK/sc/args" "$WORK/sc/rollback" "$WORK/sc/bad" "$WORK/sc/cross" "$WORK/run-out"

cat > "$WORK/sc/single/main.blood" <<'EOF'
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("ParityBox", 1.0, 2.0, 3.0)?
}
EOF

cat > "$WORK/sc/multi/helper.blood" <<'EOF'
pub fn add_helper_box(s: baku.Scene, name: str, w: f32) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box(name, w, w, w)?
}
EOF

cat > "$WORK/sc/multi/main.blood" <<'EOF'
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "MultiBox")
    add_helper_box(s, name, 1.5)?
}
EOF

cat > "$WORK/sc/args/main.blood" <<'EOF'
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "DefaultArgBox")
    let size = baku.arg_f32("size", 1.0)
    let count = baku.arg_u32("count", 1u32)
    let flag = baku.arg_bool("flag", false)
    let _ = baku.arg_count()
    let tag = if flag { "${name}_flagged_${count}" } else { "${name}_plain_${count}" }
    let _ = s.box(tag, size, size, size)?
}
EOF

cat > "$WORK/sc/rollback/main.blood" <<'EOF'
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("GhostShouldRollback", 1.0, 1.0, 1.0)?
    fail baku.BaError { status: baku.BA_INVALID_ARGUMENT }
}
EOF

cat > "$WORK/sc/bad/main.blood" <<'EOF'
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let broken = @@@ syntax error
}
EOF

cat > "$WORK/sc/cross/main.blood" <<'EOF'
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("CrossRustToBlood", 0.5, 0.5, 0.5)?
}
EOF

if [ "$B_READY" -eq 1 ] && [ "$R_READY" -eq 1 ]; then
    # 4a. Single-file zero-boilerplate run (cold)
    rc_b=0; rc_r=0
    run_b run "$WORK/sc/single/main.blood" >"$WORK/run-out/single.b.out" 2>"$WORK/run-out/single.b.err" || rc_b=$?
    run_r run "$WORK/sc/single/main.blood" >"$WORK/run-out/single.r.out" 2>"$WORK/run-out/single.r.err" || rc_r=$?
    if [ "$rc_b" -eq 0 ] && [ "$rc_r" -eq 0 ]; then
        pass "single-file ba run succeeded on both Blood and Rust stacks"
    else
        fail "single-file ba run failed" "exit rust=$rc_r blood=$rc_b b_err=$(head -n 3 "$WORK/run-out/single.b.err" | tr '\n' ' ')"
    fi

    run_b scene.inspect >"$WORK/run-out/insp1.b.out" 2>"$WORK/run-out/insp1.b.err" || true
    run_r scene.inspect >"$WORK/run-out/insp1.r.out" 2>"$WORK/run-out/insp1.r.err" || true
    if grep -Fq "ParityBox" "$WORK/run-out/insp1.b.out" && grep -Fq "ParityBox" "$WORK/run-out/insp1.r.out"; then
        pass "ParityBox present in scene.inspect on both stacks"
    else
        fail "ParityBox missing from scene.inspect"
    fi

    # 4b. Inspect compiled direct plugin in <runtime>/blood-cache/
    PLUGIN_PATH=$(extract_str_field "$WORK/run-out/single.b.out" "plugin")
    if [ -z "$PLUGIN_PATH" ] || [ ! -f "$PLUGIN_PATH" ]; then
        PLUGIN_PATH=$(find "$RT_B/blood-cache" -maxdepth 2 -name "*.$LIB_EXT" -type f 2>/dev/null | head -n 1 || true)
    fi
    if [ -n "$PLUGIN_PATH" ] && [ -f "$PLUGIN_PATH" ]; then
        info "inspecting compiled plugin: $PLUGIN_PATH"
        if has_exported_sym "$PLUGIN_PATH" "ba_blood_entry_direct"; then
            pass "compiled plugin exports ba_blood_entry_direct"
        else
            fail "compiled plugin does NOT export ba_blood_entry_direct" "$PLUGIN_PATH"
        fi
        if has_any_sym "$PLUGIN_PATH" "ba_hotload_bind" || has_any_sym "$PLUGIN_PATH" "ba_hotload_unbind"; then
            fail "compiled plugin still references ba_hotload_bind/ba_hotload_unbind" "$PLUGIN_PATH"
        else
            pass "compiled plugin has NO ba_hotload_bind or ba_hotload_unbind"
        fi
        if [ "$OS" = "Darwin" ]; then
            if otool -L "$PLUGIN_PATH" 2>/dev/null | grep -Fq "@rpath/libba_ffi.dylib"; then
                pass "compiled plugin links @rpath/libba_ffi.dylib"
            else
                fail "compiled plugin missing @rpath/libba_ffi.dylib in otool -L"
            fi
        else
            if readelf -d "$PLUGIN_PATH" 2>/dev/null | grep -F "(NEEDED)" | grep -Fq "[libba_ffi.so]"; then
                pass "compiled plugin has NEEDED [libba_ffi.so]"
            else
                fail "compiled plugin missing NEEDED [libba_ffi.so] in readelf -d"
            fi
        fi
    else
        fail "no compiled .$LIB_EXT plugin found in $RT_B/blood-cache/"
    fi

    WS_DIRECT="$RT_B/blood-cache/ws-direct"
    if [ -d "$WS_DIRECT" ]; then
        SHIM_COUNT=$(find "$WS_DIRECT" \( -name "hotload_shim.c" -o -name "hotload.blood" \) | wc -l | tr -d '[:space:]')
        if [ "$SHIM_COUNT" -eq 0 ]; then
            pass "blood-cache/ws-direct contains ZERO hotload_shim.c and ZERO hotload.blood"
        else
            fail "blood-cache/ws-direct contains legacy hotload files" "count=$SHIM_COUNT"
        fi
    else
        fail "blood-cache/ws-direct directory does not exist" "$WS_DIRECT"
    fi

    # 4c. Cold vs warm compile_ms across 5 runs
    COLD_MS=$(extract_raw_field "$WORK/run-out/single.b.out" "compile_ms")
    WARM_LIST=""
    WARM_FILE="$WORK/run-out/warm_ms.txt"
    : > "$WARM_FILE"
    warm_hits=0
    for n in 1 2 3 4 5; do
        run_b run "$WORK/sc/single/main.blood" >"$WORK/run-out/warm_${n}.out" 2>"$WORK/run-out/warm_${n}.err" || true
        wms=$(extract_raw_field "$WORK/run-out/warm_${n}.out" "compile_ms")
        whit=$(extract_raw_field "$WORK/run-out/warm_${n}.out" "cache_hit")
        if [ "$whit" = "true" ]; then
            warm_hits=$((warm_hits + 1))
        fi
        if [ -n "$wms" ]; then
            printf '%s\n' "$wms" >> "$WARM_FILE"
            WARM_LIST="${WARM_LIST} ${wms}ms"
        fi
    done
    R_COLD_MS=$(extract_raw_field "$WORK/run-out/single.r.out" "compile_ms")
    R_WARM_LIST=""
    for n in 1 2 3 4 5; do
        run_r run "$WORK/sc/single/main.blood" >"$WORK/run-out/rwarm_${n}.out" 2>"$WORK/run-out/rwarm_${n}.err" || true
        rwms=$(extract_raw_field "$WORK/run-out/rwarm_${n}.out" "compile_ms")
        if [ -n "$rwms" ]; then
            R_WARM_LIST="${R_WARM_LIST} ${rwms}ms"
        fi
    done
    info "Blood ba run compile_ms: cold=${COLD_MS:-?}ms, warm(5)=[${WARM_LIST# }]"
    info "Rust  ba run compile_ms: cold=${R_COLD_MS:-?}ms, warm(5)=[${R_WARM_LIST# }]"
    if [ "$warm_hits" -eq 5 ] && [ -s "$WARM_FILE" ]; then
        MED_MS=$(sort -n "$WARM_FILE" | sed -n '3p')
        if awk -v m="$MED_MS" -v lim="$WARM_COMPILE_MAX_MS" 'BEGIN { exit !(m < lim) }'; then
            pass "warm cached compile_ms median=${MED_MS}ms < ${WARM_COMPILE_MAX_MS}ms (5/5 cache_hit=true)"
        else
            fail "warm cached compile_ms median=${MED_MS}ms >= ${WARM_COMPILE_MAX_MS}ms" "runs=[${WARM_LIST# }]"
        fi
    else
        fail "warm cached ba run did not report 5/5 cache_hit=true" "hits=$warm_hits"
    fi

    # 4d. Multi-file local modules: dir/main.blood AND ./dir/
    rc_m1=0; rc_m2=0
    run_b run "$WORK/sc/multi/main.blood" -- name=MultiFileA >"$WORK/run-out/m1.out" 2>"$WORK/run-out/m1.err" || rc_m1=$?
    (cd "$WORK/sc" && run_b run ./multi/ -- name=MultiFileB >"$WORK/run-out/m2.out" 2>"$WORK/run-out/m2.err") || rc_m2=$?
    run_b scene.inspect >"$WORK/run-out/insp_m.out" 2>/dev/null || true
    if [ "$rc_m1" -eq 0 ] && grep -Fq "MultiFileA" "$WORK/run-out/insp_m.out"; then
        pass "multi-file ba run dir/main.blood created MultiFileA"
    else
        fail "multi-file ba run dir/main.blood failed" "exit=$rc_m1"
    fi
    if [ "$rc_m2" -eq 0 ] && grep -Fq "MultiFileB" "$WORK/run-out/insp_m.out"; then
        pass "multi-file ba run ./dir/ created MultiFileB"
    else
        fail "multi-file ba run ./dir/ failed" "exit=$rc_m2"
    fi

    # 4e. Typed CLI args: --arg key=val, -- key=val, -- --flag + identical artifact_hash & cache_hit
    rc_a1=0; rc_a2=0
    run_b run "$WORK/sc/args/main.blood" --arg name=Alpha -- size=2.0 count=3 --flag \
        >"$WORK/run-out/a1.out" 2>"$WORK/run-out/a1.err" || rc_a1=$?
    run_b run "$WORK/sc/args/main.blood" --arg name=Beta -- size=0.5 count=7 \
        >"$WORK/run-out/a2.out" 2>"$WORK/run-out/a2.err" || rc_a2=$?
    run_b scene.inspect >"$WORK/run-out/insp_a.out" 2>/dev/null || true
    H1=$(extract_str_field "$WORK/run-out/a1.out" "artifact_hash")
    H2=$(extract_str_field "$WORK/run-out/a2.out" "artifact_hash")
    A2_HIT=$(extract_raw_field "$WORK/run-out/a2.out" "cache_hit")
    if [ "$rc_a1" -eq 0 ] && [ "$rc_a2" -eq 0 ] \
        && grep -Fq "Alpha_flagged_3" "$WORK/run-out/insp_a.out" \
        && grep -Fq "Beta_plain_7" "$WORK/run-out/insp_a.out"; then
        pass "typed CLI args (--arg, -- key=val, -- --flag) read accurately by script"
    else
        fail "typed CLI args check failed" "rc1=$rc_a1 rc2=$rc_a2"
    fi
    if [ -n "$H1" ] && [ "$H1" = "$H2" ] && [ "$A2_HIT" = "true" ]; then
        pass "changing script args keeps identical artifact_hash ($H1) and cache_hit=true"
    else
        fail "changing script args broke cache reuse" "h1='$H1' h2='$H2' cache_hit='$A2_HIT'"
    fi

    # 4f. Transactional atomic rollback: runtime error
    rc_rb_b=0; rc_rb_r=0
    run_b run "$WORK/sc/rollback/main.blood" >"$WORK/run-out/rb.b.out" 2>"$WORK/run-out/rb.b.err" || rc_rb_b=$?
    run_r run "$WORK/sc/rollback/main.blood" >"$WORK/run-out/rb.r.out" 2>"$WORK/run-out/rb.r.err" || rc_rb_r=$?
    cat "$WORK/run-out/rb.b.out" "$WORK/run-out/rb.b.err" > "$WORK/run-out/rb.b.all"
    RB_FLAG=$(extract_raw_field "$WORK/run-out/rb.b.all" "rolled_back")
    run_b scene.inspect >"$WORK/run-out/insp_rb.out" 2>/dev/null || true
    if [ "$rc_rb_b" -ne 0 ] && [ "$RB_FLAG" = "true" ] && ! grep -Fq "GhostShouldRollback" "$WORK/run-out/insp_rb.out"; then
        pass "runtime error rolled back atomically (rolled_back=true, exit=$rc_rb_b, rust_exit=$rc_rb_r)"
    else
        fail "runtime error rollback failed" "exit=$rc_rb_b rolled_back='$RB_FLAG' ghost_present=$(grep -Fq GhostShouldRollback "$WORK/run-out/insp_rb.out" && echo yes || echo no)"
    fi

    # 4g. Compile error: non-zero exit, scene unchanged
    run_b scene.inspect >"$WORK/run-out/insp_pre_bad.out" 2>/dev/null || true
    rc_bad=0
    run_b run "$WORK/sc/bad/main.blood" >"$WORK/run-out/bad.out" 2>"$WORK/run-out/bad.err" || rc_bad=$?
    run_b scene.inspect >"$WORK/run-out/insp_post_bad.out" 2>/dev/null || true
    if [ "$rc_bad" -ne 0 ] && cmp -s "$WORK/run-out/insp_pre_bad.out" "$WORK/run-out/insp_post_bad.out"; then
        pass "compile error returned non-zero (exit=$rc_bad) and left scene unchanged"
    else
        fail "compile error handling failed" "exit=$rc_bad"
    fi
else
    fail "skipping section 4 because a daemon failed to start"
fi

# ---------------------------------------------------------------------------
# 5. Typed Zero-JSON `ba edit` Parity
# ---------------------------------------------------------------------------
section "5: Typed Zero-JSON ba edit Parity"

ED_R="$WORK/edit-r"
ED_B="$WORK/edit-b"
mkdir -p "$ED_R/frames" "$ED_B/frames" "$WORK/edit-out"
write_wav_48k "$ED_R/voice.wav"
cp "$ED_R/voice.wav" "$ED_B/voice.wav"
FIXTURE_PNG="$ROOT/bindings/blood/examples/gauge.png"
if [ -f "$FIXTURE_PNG" ]; then
    cp "$FIXTURE_PNG" "$ED_R/card.png"
    cp "$FIXTURE_PNG" "$ED_R/frames/f01.png"
    cp "$FIXTURE_PNG" "$ED_R/frames/f02.png"
    cp "$FIXTURE_PNG" "$ED_B/card.png"
    cp "$FIXTURE_PNG" "$ED_B/frames/f01.png"
    cp "$FIXTURE_PNG" "$ED_B/frames/f02.png"
fi

ED_IDX=0
check_edit_parity() {
    local label="$1"
    shift
    ED_IDX=$((ED_IDX + 1))
    local ro="$WORK/edit-out/${ED_IDX}.r.out"
    local re="$WORK/edit-out/${ED_IDX}.r.err"
    local bo="$WORK/edit-out/${ED_IDX}.b.out"
    local be="$WORK/edit-out/${ED_IDX}.b.err"
    local rc_r=0; local rc_b=0

    # Replace literal @P@ placeholder with each stack's project dir.
    local r_args=()
    local b_args=()
    local a
    for a in "$@"; do
        r_args+=("${a//@P@/$ED_R}")
        b_args+=("${a//@P@/$ED_B}")
    done

    (cd "$ED_R" && BAKU_RUNTIME_DIR="$WORK/cli-r" "$RUST_BA" edit "${r_args[@]}") >"$ro" 2>"$re" || rc_r=$?
    (cd "$ED_B" && BAKU_RUNTIME_DIR="$WORK/cli-b" "$BLOOD_BA" edit "${b_args[@]}") >"$bo" 2>"$be" || rc_b=$?

    sed "s|$ED_R|<PROJ>|g" "$ro" > "${ro}.n"
    sed "s|$ED_B|<PROJ>|g" "$bo" > "${bo}.n"
    if [ "$rc_r" -eq "$rc_b" ] && cmp -s "${ro}.n" "${bo}.n"; then
        pass "edit parity: $label (exit=$rc_b)"
    else
        fail "edit parity: $label" "exit rust=$rc_r blood=$rc_b diff=$(diff -u "${ro}.n" "${bo}.n" | head -n 8 | tr '\n' ' ')"
    fi
}

check_edit_parity "init" init --project @P@ --fps 24 --size 64x64
check_edit_parity "inspect" inspect --project @P@
check_edit_parity "summary" summary --project @P@
check_edit_parity "master" master --project @P@ --lufs -16 --true-peak -1.5 --op-id op-m1
check_edit_parity "stem set" stem set --project @P@ --id vo --role dialogue --source voice.wav --at 0 --gain-db -3 --fade-in-ms 5 --fade-out-ms 5 --op-id op-s1
check_edit_parity "inspect --audio" inspect --project @P@ --audio voice.wav
if [ -f "$FIXTURE_PNG" ]; then
    check_edit_parity "overlay set" overlay set --project @P@ --id card --path card.png --start 0 --end 12 --fade-in 2 --fade-out 2 --z 10 --op-id op-o1
    check_edit_parity "overlay remove" overlay remove --project @P@ --id card --op-id op-o2
    check_edit_parity "sheet (image glob)" sheet --project @P@ --images "frames/*.png" --cols 2 --rows 1 --labels --out @P@/contact.png
    if [ -f "$ED_R/contact.png" ] && [ -f "$ED_B/contact.png" ] && cmp -s "$ED_R/contact.png" "$ED_B/contact.png"; then
        pass "edit sheet contact.png is byte-identical ($(file_size "$ED_B/contact.png") B)"
    else
        fail "edit sheet contact.png missing or differs"
    fi
    check_edit_parity "conform" conform --project @P@ --images "frames/*.png" --fps 24 --size 64x64 --out @P@/shot.mp4
else
    skip "overlay/sheet/conform (missing $FIXTURE_PNG)"
fi
check_edit_parity "stem remove" stem remove --project @P@ --id vo --op-id op-s2
check_edit_parity "take pick (missing shot)" take pick --project @P@ --shot missing --take v1 --op-id op-t1
check_edit_parity "verify --stems" verify --project @P@ --stems
check_edit_parity "verify --stems=true (reject)" verify --project @P@ --stems=true

# Duplicate-flag rejection
rc_r=0; rc_b=0
BAKU_RUNTIME_DIR="$WORK/cli-r" "$RUST_BA" edit master --project "$ED_R" --lufs -16 --lufs -14 >"$WORK/edit-out/dup.r.out" 2>"$WORK/edit-out/dup.r.err" || rc_r=$?
BAKU_RUNTIME_DIR="$WORK/cli-b" "$BLOOD_BA" edit master --project "$ED_B" --lufs -16 --lufs -14 >"$WORK/edit-out/dup.b.out" 2>"$WORK/edit-out/dup.b.err" || rc_b=$?
if [ "$rc_r" -ne 0 ] && [ "$rc_r" -eq "$rc_b" ] \
    && grep -Fq "more than once" "$WORK/edit-out/dup.b.out" "$WORK/edit-out/dup.b.err"; then
    pass "edit duplicate-flag rejection matches (exit=$rc_b)"
else
    fail "edit duplicate-flag rejection mismatch" "exit rust=$rc_r blood=$rc_b"
fi

# ---------------------------------------------------------------------------
# 6. `ba bake` & `asset.export` / `export.glb` Parity
# ---------------------------------------------------------------------------
section "6: ba bake & asset.export / export.glb Parity"

mkdir -p "$WORK/exp-out"
check_cli_exact "ba describe asset.export" "$RUST_BA" "$BLOOD_BA" describe asset.export
check_cli_exact "ba describe export.glb" "$RUST_BA" "$BLOOD_BA" describe export.glb
check_cli_exact "ba describe bake.snow" "$RUST_BA" "$BLOOD_BA" describe bake.snow

if [ "$B_READY" -eq 1 ] && [ "$R_READY" -eq 1 ]; then
    run_b session.reset >/dev/null 2>&1 || true
    run_r session.reset >/dev/null 2>&1 || true
    run_b run "$WORK/sc/single/main.blood" >/dev/null 2>&1 || true
    run_r run "$WORK/sc/single/main.blood" >/dev/null 2>&1 || true

    rc_r=0; rc_b=0
    run_r export.glb --path "$WORK/exp-out/r.glb" >"$WORK/exp-out/glb.r.out" 2>"$WORK/exp-out/glb.r.err" || rc_r=$?
    run_b export.glb --path "$WORK/exp-out/b.glb" >"$WORK/exp-out/glb.b.out" 2>"$WORK/exp-out/glb.b.err" || rc_b=$?
    sed "s|$WORK/exp-out/r.glb|<GLB>|g" "$WORK/exp-out/glb.r.out" > "$WORK/exp-out/glb.r.n"
    sed "s|$WORK/exp-out/b.glb|<GLB>|g" "$WORK/exp-out/glb.b.out" > "$WORK/exp-out/glb.b.n"
    if [ "$rc_r" -eq 0 ] && [ "$rc_b" -eq 0 ] && cmp -s "$WORK/exp-out/glb.r.n" "$WORK/exp-out/glb.b.n"; then
        pass "export.glb CLI output parity"
    else
        fail "export.glb CLI output mismatch" "exit rust=$rc_r blood=$rc_b"
    fi
    if [ -f "$WORK/exp-out/r.glb" ] && [ -f "$WORK/exp-out/b.glb" ] && cmp -s "$WORK/exp-out/r.glb" "$WORK/exp-out/b.glb"; then
        pass "export.glb file is byte-identical ($(file_size "$WORK/exp-out/b.glb") B)"
    else
        fail "export.glb file missing or differs"
    fi

    # ba bake & ba bake.snow validation parity (no Cycles worker required)
    for bake_case in "bake_empty:bake" "snow_empty:bake.snow" "snow_kebab:bake.snow --output-dir $WORK/exp-out/snow --frame 0 --resolution 16"; do
        btag="${bake_case%%:*}"
        bcmd="${bake_case#*:}"
        rc_r=0; rc_b=0
        # shellcheck disable=SC2086
        run_r $bcmd >"$WORK/exp-out/${btag}.r.out" 2>"$WORK/exp-out/${btag}.r.err" || rc_r=$?
        # shellcheck disable=SC2086
        run_b $bcmd >"$WORK/exp-out/${btag}.b.out" 2>"$WORK/exp-out/${btag}.b.err" || rc_b=$?
        if [ "$rc_r" -eq "$rc_b" ]; then
            pass "bake validation parity: $btag (exit=$rc_b)"
        else
            fail "bake validation parity: $btag" "exit rust=$rc_r blood=$rc_b"
        fi
    done
else
    fail "skipping section 6 daemon checks because a daemon failed to start"
fi

# ---------------------------------------------------------------------------
# 7. Live BKU1 (0x0f/0x8f, 0x10/0x90, 0x1a/0x9a) & BKU2 with baku_client
# ---------------------------------------------------------------------------
section "7: Live BKU1 & BKU2 with bindings/blood/baku_client"

PROBE_WS="$WORK/probe-ws"
mkdir -p "$PROBE_WS/probe" "$WORK/probe-out"
cp -R "$ROOT/bindings/blood/baku_client" "$PROBE_WS/baku_client"

cat > "$PROBE_WS/workspace.blood" <<'EOF'
Workspace {
    members: [
        "baku_client",
        "probe",
    ]
}
EOF

cat > "$PROBE_WS/probe/package.blood" <<'EOF'
Package {
    name: "probe"
    version: "0.1.0"
    entry: "probe.main"
    deps: [
        Dep { name: "baku_client", allow_ffi: true, caps: [.Net, .Fs, .Clock, .Env] }
    ]
    ffi: .Some { value: Ffi {
        symbols: ["baku_poll_fds", "baku_scm_*", "connect"]
    } }
}
EOF

cat > "$PROBE_WS/probe/main.blood" <<'EOF'
namespace probe

fn emit(line: str) needs { std.sys.Stdio } {
    let s = "$line\n"
    let b = std.bytes.of_str(s)
    let _ = try std.sys.Stdio.write_out(b.view_of())
}

fn emit_plate_err(err: baku_client.PlateError) needs { std.sys.Stdio } {
    match err {
        .Remote { raw_code, message, .. } => {
            emit("STATUS=REMOTE_ERR")
            emit("CODE=$raw_code")
            emit("MSG=$message")
        }
        _ => {
            emit("STATUS=ERR")
            emit("MSG=${err.describe()}")
        }
    }
}

pub fn main() -> u8 {
    provide { baku_client.SceneSocket, std.os.Libc, std.sys.Host } {
        let mode = std.os.env("PROBE_MODE") ?? "session_info"
        let sock = std.os.env("PROBE_SOCKET") ?? ""
        let sess = std.os.env("PROBE_SESSION") ?? "default"
        let tok = std.os.env("PROBE_TOKEN") ?? ""
        let out_path = std.os.env("PROBE_OUT") ?? ""
        let timeout_raw = std.os.env("PROBE_TIMEOUT_MS") ?? "15000"
        let timeout_u = std.num.parse_u64(timeout_raw) ?? 15000u64
        let timeout_ms = timeout_u.to_i32()

        if sock == "" {
            emit("STATUS=ERR")
            emit("MSG=missing PROBE_SOCKET")
            return 2u8
        }

        if mode == "session_info" {
            let cl = baku_client.PlateClient.for_socket(sess, sock, tok)
            cl.timeout_ms = timeout_ms
            let res = try cl.session_info(true, .None)
            match res {
                .Ok(info) => {
                    let has_dig = if info.sequence_digest.is_some() { "true" } else { "false" }
                    let dirty_s = if info.dirty { "true" } else { "false" }
                    emit("STATUS=OK")
                    emit("SESSION_ID=${info.session_id}")
                    emit("PID=${info.pid}")
                    emit("PRODUCER_GEN=${info.producer_generation}")
                    emit("SCENE=${info.scene}")
                    emit("FILEPATH=${info.filepath}")
                    emit("DIRTY=$dirty_s")
                    emit("HAS_DIGEST=$has_dig")
                    return 0u8
                }
                .Err(e) => {
                    emit_plate_err(e)
                    return 1u8
                }
            }
        }

        if mode == "render_frame" {
            let cl = baku_client.PlateClient.for_socket(sess, sock, tok)
            cl.timeout_ms = timeout_ms
            let req = baku_client.RenderFrameReq.png(1)
            req.session = sess.clone()
            req.width = 32
            req.height = 32
            req.samples = 1
            req.engine = .Cycles
            req.device = .Cpu
            req.use_cache = false
            if out_path != "" { req.path = .Some(out_path.clone()) }
            let res = try cl.render_frame(req)
            match res {
                .Ok(rec) => {
                    emit("STATUS=OK")
                    emit("FRAME=${rec.frame}")
                    emit("WIDTH=${rec.width}")
                    emit("HEIGHT=${rec.height}")
                    emit("FORMAT=${rec.file_format.as_str()}")
                    emit("BYTES=${rec.bytes}")
                    emit("PATH=${rec.path}")
                    return 0u8
                }
                .Err(e) => {
                    emit_plate_err(e)
                    return 1u8
                }
            }
        }

        if mode == "render_sequence" {
            let cl = baku_client.PlateClient.for_socket(sess, sock, tok)
            cl.timeout_ms = timeout_ms
            let req = baku_client.RenderSequenceReq.range(1, 2, 1)
            req.session = sess.clone()
            req.width = 32
            req.height = 32
            req.samples = 1
            req.engine = .Cycles
            req.device = .Cpu
            req.file_format = .Png
            req.use_cache = false
            if out_path != "" { req.output_dir = .Some(out_path.clone()) }
            let res = try cl.render_sequence(req)
            match res {
                .Ok(rec) => {
                    emit("STATUS=OK")
                    emit("TOTAL=${rec.total_count()}")
                    emit("CACHED=${rec.cached_count}")
                    emit("RENDERED=${rec.rendered_count}")
                    emit("DIGEST=${rec.sequence_digest}")
                    return 0u8
                }
                .Err(e) => {
                    emit_plate_err(e)
                    return 1u8
                }
            }
        }

        if mode == "bku2_hello" {
            let conn = baku_client.Bku2Conn {}
            let start_ns = std.sys.Clock.now()
            if !conn.dial(sock, tok, false, start_ns) {
                emit("STATUS=ERR")
                emit("MSG=bku2 dial failed")
                return 1u8
            }
            defer { conn.close() }
            let deadline_ns = start_ns + timeout_u * 1000000u64
            let frames: Vec<baku_client.Bku2RawFrame> = []
            loop {
                let now_ns = std.sys.Clock.now()
                if now_ns >= deadline_ns {
                    emit("STATUS=ERR")
                    emit("MSG=bku2 hello timeout")
                    return 1u8
                }
                let _ = conn.flush_tx()
                let fds = [baku_client.PollFd { fd: conn.raw, events: baku_client.POLLIN, revents: 0 }]
                let _ = baku_client.SceneSocket.poll_fds(mut fds, 1, 100)
                frames.clear()
                let ok = conn.pump_rx(mut frames, std.sys.Clock.now())
                for fr in frames {
                    if fr.scm_fd >= 0 { let _ = baku_client.SceneSocket.close_fd(fr.scm_fd) }
                    if fr.frame_kind == baku_client.FRAME_HELLO {
                        if baku_client.decode_bku2_hello(fr.payload.view_of()) is .Some(h) {
                            emit("STATUS=OK")
                            emit("WELCOMED=true")
                            emit("PROTO=${h.proto}")
                            return 0u8
                        }
                    }
                }
                if !ok || conn.failed {
                    emit("STATUS=ERR")
                    emit("MSG=${conn.error}")
                    return 1u8
                }
            }
        }

        emit("STATUS=ERR")
        emit("MSG=unknown mode $mode")
        2u8
    }
}
EOF

PROBE_BIN="$WORK/probe-bin"
if (cd "$PROBE_WS" && "$BLOOD_BIN" build --no-color probe.main -o "$PROBE_BIN" >"$WORK/probe-out/build.log" 2>&1); then
    pass "built pure-Blood baku_client BKU1/BKU2 probe"
else
    fail "failed to build pure-Blood baku_client probe" "$(head -n 6 "$WORK/probe-out/build.log" | tr '\n' ' ')"
fi

if [ -x "$PROBE_BIN" ] && [ "$B_READY" -eq 1 ] && [ "$R_READY" -eq 1 ]; then
    # 0x0f -> 0x8f SessionInfo
    PROBE_MODE=session_info PROBE_SOCKET="$B_SOCK" PROBE_SESSION="$SESS" PROBE_TOKEN="$TOK" "$PROBE_BIN" >"$WORK/probe-out/si.b" 2>&1 || true
    PROBE_MODE=session_info PROBE_SOCKET="$R_SOCK" PROBE_SESSION="$SESS" PROBE_TOKEN="$TOK" "$PROBE_BIN" >"$WORK/probe-out/si.r" 2>&1 || true
    grep -Ev '^(PID|PRODUCER_GEN)=' "$WORK/probe-out/si.b" > "$WORK/probe-out/si.b.n"
    grep -Ev '^(PID|PRODUCER_GEN)=' "$WORK/probe-out/si.r" > "$WORK/probe-out/si.r.n"
    if [ "$(kv_get "$WORK/probe-out/si.b" STATUS)" = "OK" ] && cmp -s "$WORK/probe-out/si.b.n" "$WORK/probe-out/si.r.n"; then
        pass "BKU1 0x0f/0x8f SessionInfo matches Rust ba-daemon (pid=$(kv_get "$WORK/probe-out/si.b" PID))"
    else
        fail "BKU1 0x0f/0x8f SessionInfo mismatch" "blood=$(tr '\n' ' ' < "$WORK/probe-out/si.b") rust=$(tr '\n' ' ' < "$WORK/probe-out/si.r")"
    fi

    # 0x0f with wrong token -> AUTH_ERROR
    PROBE_MODE=session_info PROBE_SOCKET="$B_SOCK" PROBE_SESSION="$SESS" PROBE_TOKEN="bad-tok" "$PROBE_BIN" >"$WORK/probe-out/si_bad.b" 2>&1 || true
    if [ "$(kv_get "$WORK/probe-out/si_bad.b" STATUS)" = "REMOTE_ERR" ] && [ "$(kv_get "$WORK/probe-out/si_bad.b" CODE)" = "AUTH_ERROR" ]; then
        pass "BKU1 0x0f wrong token rejected with AUTH_ERROR"
    else
        fail "BKU1 0x0f wrong token did not return AUTH_ERROR" "$(tr '\n' ' ' < "$WORK/probe-out/si_bad.b")"
    fi

    # Internal Blood ba __bku1_ping (direct AF_UNIX BKU1 0x0f/0x8f via baku_client)
    rc_bp=0
    run_b __bku1_ping >"$WORK/probe-out/bku1_ping.out" 2>"$WORK/probe-out/bku1_ping.err" || rc_bp=$?
    if [ "$rc_bp" -eq 0 ] && grep -F "bku1 ok session=$SESS" "$WORK/probe-out/bku1_ping.out" >/dev/null; then
        pass "Blood ba __bku1_ping: $(tr -d '\n' < "$WORK/probe-out/bku1_ping.out")"
    else
        fail "Blood ba __bku1_ping failed" "exit=$rc_bp out=$(tr '\n' ' ' < "$WORK/probe-out/bku1_ping.out") err=$(tr '\n' ' ' < "$WORK/probe-out/bku1_ping.err")"
    fi

    # Add a camera to both scenes so 0x10/0x90 and 0x1a/0x9a exercise live Cycles rendering when available.
    mkdir -p "$WORK/sc/cam"
    cat > "$WORK/sc/cam/main.blood" <<'EOF'
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.add_camera("ParityCam", baku.camera(50.0).at(0.0, -6.0, 2.0))?
}
EOF
    run_b run "$WORK/sc/cam/main.blood" >/dev/null 2>&1 || true
    run_r run "$WORK/sc/cam/main.blood" >/dev/null 2>&1 || true

    # 0x10 -> 0x90 RenderFrame (parity of OK receipt or REMOTE_ERR code)
    PROBE_MODE=render_frame PROBE_SOCKET="$B_SOCK" PROBE_SESSION="$SESS" PROBE_TOKEN="$TOK" PROBE_OUT="$WORK/probe-out/rf_b.png" "$PROBE_BIN" >"$WORK/probe-out/rf.b" 2>&1 || true
    PROBE_MODE=render_frame PROBE_SOCKET="$R_SOCK" PROBE_SESSION="$SESS" PROBE_TOKEN="$TOK" PROBE_OUT="$WORK/probe-out/rf_r.png" "$PROBE_BIN" >"$WORK/probe-out/rf.r" 2>&1 || true
    RF_SB=$(kv_get "$WORK/probe-out/rf.b" STATUS)
    RF_SR=$(kv_get "$WORK/probe-out/rf.r" STATUS)
    if [ "$RF_SB" = "OK" ] && [ "$RF_SR" = "OK" ]; then
        pass "BKU1 0x10/0x90 RenderFrame succeeded on both (bytes=$(kv_get "$WORK/probe-out/rf.b" BYTES))"
    elif [ "$RF_SB" = "REMOTE_ERR" ] && [ "$RF_SR" = "REMOTE_ERR" ] && [ "$(kv_get "$WORK/probe-out/rf.b" CODE)" = "$(kv_get "$WORK/probe-out/rf.r" CODE)" ]; then
        pass "BKU1 0x10/0x90 RenderFrame error parity (CODE=$(kv_get "$WORK/probe-out/rf.b" CODE))"
    else
        fail "BKU1 0x10/0x90 RenderFrame mismatch" "blood=$(tr '\n' ' ' < "$WORK/probe-out/rf.b") rust=$(tr '\n' ' ' < "$WORK/probe-out/rf.r")"
    fi

    # 0x1a -> 0x9a RenderSequence (parity of OK receipt or REMOTE_ERR code)
    mkdir -p "$WORK/probe-out/rs_b" "$WORK/probe-out/rs_r"
    PROBE_MODE=render_sequence PROBE_SOCKET="$B_SOCK" PROBE_SESSION="$SESS" PROBE_TOKEN="$TOK" PROBE_OUT="$WORK/probe-out/rs_b" "$PROBE_BIN" >"$WORK/probe-out/rs.b" 2>&1 || true
    PROBE_MODE=render_sequence PROBE_SOCKET="$R_SOCK" PROBE_SESSION="$SESS" PROBE_TOKEN="$TOK" PROBE_OUT="$WORK/probe-out/rs_r" "$PROBE_BIN" >"$WORK/probe-out/rs.r" 2>&1 || true
    RS_SB=$(kv_get "$WORK/probe-out/rs.b" STATUS)
    RS_SR=$(kv_get "$WORK/probe-out/rs.r" STATUS)
    if [ "$RS_SB" = "OK" ] && [ "$RS_SR" = "OK" ] && [ "$(kv_get "$WORK/probe-out/rs.b" TOTAL)" = "$(kv_get "$WORK/probe-out/rs.r" TOTAL)" ]; then
        pass "BKU1 0x1a/0x9a RenderSequence succeeded on both (total=$(kv_get "$WORK/probe-out/rs.b" TOTAL))"
    elif [ "$RS_SB" = "REMOTE_ERR" ] && [ "$RS_SR" = "REMOTE_ERR" ] && [ "$(kv_get "$WORK/probe-out/rs.b" CODE)" = "$(kv_get "$WORK/probe-out/rs.r" CODE)" ]; then
        pass "BKU1 0x1a/0x9a RenderSequence error parity (CODE=$(kv_get "$WORK/probe-out/rs.b" CODE))"
    else
        fail "BKU1 0x1a/0x9a RenderSequence mismatch" "blood=$(tr '\n' ' ' < "$WORK/probe-out/rs.b") rust=$(tr '\n' ' ' < "$WORK/probe-out/rs.r")"
    fi

    # BKU2 handshake
    PROBE_MODE=bku2_hello PROBE_SOCKET="$B_SOCK" PROBE_SESSION="$SESS" PROBE_TOKEN="$TOK" PROBE_TIMEOUT_MS=5000 "$PROBE_BIN" >"$WORK/probe-out/b2.b" 2>&1 || true
    PROBE_MODE=bku2_hello PROBE_SOCKET="$R_SOCK" PROBE_SESSION="$SESS" PROBE_TOKEN="$TOK" PROBE_TIMEOUT_MS=5000 "$PROBE_BIN" >"$WORK/probe-out/b2.r" 2>&1 || true
    if [ "$(kv_get "$WORK/probe-out/b2.b" STATUS)" = "OK" ] && cmp -s "$WORK/probe-out/b2.b" "$WORK/probe-out/b2.r"; then
        pass "BKU2 HELLO handshake matches Rust ba-daemon (proto=$(kv_get "$WORK/probe-out/b2.b" PROTO))"
    else
        fail "BKU2 HELLO handshake mismatch" "blood=$(tr '\n' ' ' < "$WORK/probe-out/b2.b") rust=$(tr '\n' ' ' < "$WORK/probe-out/b2.r")"
    fi
fi

# ---------------------------------------------------------------------------
# 8. Cross-Compatibility Matrix
# ---------------------------------------------------------------------------
section "8: Cross-Compatibility Matrix"

mkdir -p "$WORK/rt-xr" "$WORK/rt-xb" "$WORK/xr-out"
if [ "$B_READY" -eq 1 ] && [ "$R_READY" -eq 1 ]; then
    # Rust ba -> Blood ba-daemon
    for c in "session.info" "session.ping"; do
        rc=0
        BAKU_RUNTIME_DIR="$WORK/rt-xr" "$RUST_BA" --runtime-dir "$WORK/rt-xr" --socket "$B_SOCK" --session "$SESS" --token "$TOK" --no-start "$c" \
            >"$WORK/xr-out/r2b_${c}.out" 2>"$WORK/xr-out/r2b_${c}.err" || rc=$?
        if [ "$rc" -eq 0 ]; then
            pass "cross: Rust ba -> Blood ba-daemon ($c)"
        else
            fail "cross: Rust ba -> Blood ba-daemon ($c)" "exit=$rc"
        fi
    done

    # Share RT_B so Rust ba's compiled legacy plugin sits inside Blood ba-daemon's trusted blood-cache/.
    rc=0
    BAKU_RUNTIME_DIR="$RT_B" "$RUST_BA" --runtime-dir "$RT_B" --socket "$B_SOCK" --session "$SESS" --token "$TOK" --no-start \
        run "$WORK/sc/cross/main.blood" >"$WORK/xr-out/r2b_run.out" 2>"$WORK/xr-out/r2b_run.err" || rc=$?
    CROSS_PLUGIN=$(extract_str_field "$WORK/xr-out/r2b_run.out" "plugin")
    run_b scene.inspect >"$WORK/xr-out/r2b_insp.out" 2>/dev/null || true
    if [ "$rc" -eq 0 ] && grep -Fq "CrossRustToBlood" "$WORK/xr-out/r2b_insp.out" \
        && [ -n "$CROSS_PLUGIN" ] && has_exported_sym "$CROSS_PLUGIN" "ba_blood_entry" \
        && ! has_exported_sym "$CROSS_PLUGIN" "ba_blood_entry_direct"; then
        pass "cross: Rust ba -> Blood ba-daemon (ba run legacy ba_blood_entry shim fallback)"
    else
        fail "cross: Rust ba -> Blood ba-daemon (ba run legacy shim fallback)" "exit=$rc plugin=$CROSS_PLUGIN err=$(head -n 3 "$WORK/xr-out/r2b_run.err" | tr '\n' ' ')"
    fi

    # Blood ba -> Rust ba-daemon
    for c in "session.info" "session.ping" "status"; do
        rc=0
        BAKU_RUNTIME_DIR="$WORK/rt-xb" "$BLOOD_BA" --runtime-dir "$WORK/rt-xb" --socket "$R_SOCK" --session "$SESS" --token "$TOK" --no-start "$c" \
            >"$WORK/xr-out/b2r_${c}.out" 2>"$WORK/xr-out/b2r_${c}.err" || rc=$?
        if [ "$rc" -eq 0 ]; then
            pass "cross: Blood ba -> Rust ba-daemon ($c)"
        else
            fail "cross: Blood ba -> Rust ba-daemon ($c)" "exit=$rc"
        fi
    done

    # Share RT_R so Blood ba's compiled legacy fallback plugin sits inside Rust ba-daemon's trusted blood-cache/.
    mkdir -p "$WORK/sc/cross-b2r"
    cat > "$WORK/sc/cross-b2r/main.blood" <<'EOF'
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("CrossBloodToRust", 0.5, 0.5, 0.5)?
}
EOF
    rc=0
    BAKU_RUNTIME_DIR="$RT_R" "$BLOOD_BA" --runtime-dir "$RT_R" --socket "$R_SOCK" --session "$SESS" --token "$TOK" --no-start \
        run "$WORK/sc/cross-b2r/main.blood" >"$WORK/xr-out/b2r_run.out" 2>"$WORK/xr-out/b2r_run.err" || rc=$?
    CROSS_B2R_PLUGIN=$(extract_str_field "$WORK/xr-out/b2r_run.out" "plugin")
    run_r scene.inspect >"$WORK/xr-out/b2r_insp.out" 2>/dev/null || true
    if [ "$rc" -eq 0 ] && grep -Fq "CrossBloodToRust" "$WORK/xr-out/b2r_insp.out" \
        && [ -n "$CROSS_B2R_PLUGIN" ] && has_exported_sym "$CROSS_B2R_PLUGIN" "ba_blood_entry" \
        && ! has_exported_sym "$CROSS_B2R_PLUGIN" "ba_blood_entry_direct"; then
        pass "cross: Blood ba -> Rust ba-daemon (ba run legacy ba_blood_entry fallback)"
    else
        fail "cross: Blood ba -> Rust ba-daemon (ba run legacy fallback)" "exit=$rc plugin=$CROSS_B2R_PLUGIN err=$(head -n 3 "$WORK/xr-out/b2r_run.err" | tr '\n' ' ')"
    fi
else
    fail "skipping section 8 because a daemon failed to start"
fi

# ---------------------------------------------------------------------------
# 9. Repo Hygiene Checks
# ---------------------------------------------------------------------------
section "9: Repo Hygiene Checks"

GH_DIFF=$(git -C "$ROOT" diff --name-only "$BASE_COMMIT" -- .github/ 2>/dev/null || true)
GH_UNTRACKED=$(git -C "$ROOT" ls-files --others --exclude-standard -- .github/ 2>/dev/null || true)
if [ -z "$GH_DIFF" ] && [ -z "$GH_UNTRACKED" ]; then
    pass "zero .github/ edits since $BASE_COMMIT"
else
    fail ".github/ modified or has untracked files" "$(printf '%s %s' "$GH_DIFF" "$GH_UNTRACKED" | tr '\n' ' ')"
fi

NEW_FORBIDDEN=$(
    {
        git -C "$ROOT" diff --name-only --diff-filter=A "$BASE_COMMIT" 2>/dev/null || true
        git -C "$ROOT" ls-files --others --exclude-standard 2>/dev/null || true
    } | grep -E '\.(py|js|ts|mjs|cjs)$' | sort -u || true
)
if [ -z "$NEW_FORBIDDEN" ]; then
    pass "zero new .py/.js/.ts files since $BASE_COMMIT"
else
    fail "new .py/.js/.ts files detected" "$(printf '%s' "$NEW_FORBIDDEN" | tr '\n' ' ')"
fi

# ---------------------------------------------------------------------------
# Scoreboard
# ---------------------------------------------------------------------------
printf '\n======================================================================\n'
printf 'SCOREBOARD: PASS=%d  FAIL=%d  SKIP=%d\n' "$PASS_COUNT" "$FAIL_COUNT" "$SKIP_COUNT"
printf '======================================================================\n'
if [ "$FAIL_COUNT" -gt 0 ]; then
    printf 'Failed checks:\n%s' "$FAIL_LIST"
    exit 1
fi
exit 0