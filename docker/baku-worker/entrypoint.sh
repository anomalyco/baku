#!/bin/sh
set -eu
umask 077
ulimit -c 0

# No arbitrary command overrides, ticket arguments, or trace of the bearer in
# env's argument list. Only --cycles-worker <cycles|blood> is accepted.
# Debian's /bin/sh passes the here-document through a pipe.
cli_cycles_worker=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --cycles-worker)
            if [ "$#" -lt 2 ]; then
                echo 'baku-worker: --cycles-worker requires a value (cycles|blood)' >&2
                exit 64
            fi
            cli_cycles_worker="$2"
            shift 2
            ;;
        --cycles-worker=*)
            cli_cycles_worker="${1#--cycles-worker=}"
            shift
            ;;
        *)
            echo "baku-worker: unsupported argument '$1' (only --cycles-worker cycles|blood is accepted)" >&2
            exit 64
            ;;
    esac
done

to_lower() {
    printf '%s' "$1" | tr '[:upper:]' '[:lower:]'
}

cycles_worker="cycles"
if [ -n "$cli_cycles_worker" ]; then
    case "$(to_lower "$cli_cycles_worker")" in
        cycles) cycles_worker="cycles" ;;
        blood|blood-cycles) cycles_worker="blood" ;;
        *)
            echo "baku-worker: invalid --cycles-worker value '$cli_cycles_worker' (expected cycles or blood)" >&2
            exit 64
            ;;
    esac
else
    if [ "${BAKU_CYCLES_WORKER+x}" = x ] && [ -n "$BAKU_CYCLES_WORKER" ]; then
        case "$(to_lower "$BAKU_CYCLES_WORKER")" in
            cycles) ;;
            blood|blood-cycles) cycles_worker="blood" ;;
            *)
                echo "baku-worker: invalid BAKU_CYCLES_WORKER value '$BAKU_CYCLES_WORKER' (expected cycles or blood)" >&2
                exit 64
                ;;
        esac
    fi
    if [ "${BA_BLOOD_CYCLES+x}" = x ] && [ -n "$BA_BLOOD_CYCLES" ]; then
        case "$(to_lower "$BA_BLOOD_CYCLES")" in
            1|true|yes|on) cycles_worker="blood" ;;
            0|false|no|off) ;;
            *)
                echo "baku-worker: invalid BA_BLOOD_CYCLES value '$BA_BLOOD_CYCLES' (expected 1/true/yes/on or 0/false/no/off)" >&2
                exit 64
                ;;
        esac
    fi
fi

cycles_worker_bin=""
if [ "$cycles_worker" = "blood" ]; then
    cycles_worker_bin="/opt/baku/lib/cycles/ba-blood-cycles-worker"
    if [ ! -x "$cycles_worker_bin" ]; then
        echo "baku-worker: blood Cycles worker requested, but $cycles_worker_bin is not installed or not executable in this image" >&2
        exit 1
    fi
fi

if [ "${BAKU_JOIN_TOKEN+x}" = x ]; then
    [ "${#BAKU_JOIN_TOKEN}" -le 8192 ] || exit 64
    case "$BAKU_JOIN_TOKEN" in
        *[!a-z0-9_]*) exit 64 ;;
    esac
    exec 0<<TICKET
$BAKU_JOIN_TOKEN
TICKET
    unset BAKU_JOIN_TOKEN
fi

if [ "$(/usr/bin/env -i /usr/bin/id -u </dev/null)" != 10001 ]; then
    echo 'baku-worker requires its unprivileged image user' >&2
    exit 1
fi
shared_cache=""
if [ "${BAKU_SHARED_CACHE_DIR+x}" = x ] && [ -n "$BAKU_SHARED_CACHE_DIR" ]; then
    [ "${#BAKU_SHARED_CACHE_DIR}" -le 128 ] || exit 64
    case "$BAKU_SHARED_CACHE_DIR" in
        *[!A-Za-z0-9._/-]*|*//*|*/../*|*/..|*/./*|*/.|*/) exit 64 ;;
        /workspace/*|/mnt/*|/runpod-volume|/runpod-volume/*|/vol/*|/volumes/*|/cache/*|/shared/*)
            shared_cache="$BAKU_SHARED_CACHE_DIR" ;;
        *) exit 64 ;;
    esac
fi
cache_gb=""
if [ "${BAKU_FARM_CACHE_GB+x}" = x ] && [ -n "$BAKU_FARM_CACHE_GB" ]; then
    [ "${#BAKU_FARM_CACHE_GB}" -le 16 ] || exit 64
    case "$BAKU_FARM_CACHE_GB" in
        *[!0-9]*) exit 64 ;;
        *) cache_gb="$BAKU_FARM_CACHE_GB" ;;
    esac
fi
cluster_id=""
if [ "${BAKU_CLUSTER_ID+x}" = x ] && [ -n "$BAKU_CLUSTER_ID" ]; then
    [ "${#BAKU_CLUSTER_ID}" -le 128 ] || exit 64
    case "$BAKU_CLUSTER_ID" in
        *[!A-Za-z0-9._:-]*) exit 64 ;;
        *) cluster_id="$BAKU_CLUSTER_ID" ;;
    esac
fi
cloud_provider=""
if [ "${BAKU_CLOUD_PROVIDER+x}" = x ] && [ -n "$BAKU_CLOUD_PROVIDER" ]; then
    [ "${#BAKU_CLOUD_PROVIDER}" -le 128 ] || exit 64
    case "$BAKU_CLOUD_PROVIDER" in
        *[!A-Za-z0-9._:-]*) exit 64 ;;
        *) cloud_provider="$BAKU_CLOUD_PROVIDER" ;;
    esac
fi
cloud_region=""
if [ "${BAKU_CLOUD_REGION+x}" = x ] && [ -n "$BAKU_CLOUD_REGION" ]; then
    [ "${#BAKU_CLOUD_REGION}" -le 128 ] || exit 64
    case "$BAKU_CLOUD_REGION" in
        *[!A-Za-z0-9._:-]*) exit 64 ;;
        *) cloud_region="$BAKU_CLOUD_REGION" ;;
    esac
fi
runpod_dc_id=""
if [ "${RUNPOD_DC_ID+x}" = x ] && [ -n "$RUNPOD_DC_ID" ]; then
    [ "${#RUNPOD_DC_ID}" -le 128 ] || exit 64
    case "$RUNPOD_DC_ID" in
        *[!A-Za-z0-9._:-]*) exit 64 ;;
        *) runpod_dc_id="$RUNPOD_DC_ID" ;;
    esac
fi
test -r /home/baku/.config/baku/farm-policy.json
exec /usr/bin/env -i PATH=/opt/baku/bin:/opt/blood:/usr/bin:/bin HOME=/home/baku \
    XDG_CONFIG_HOME=/home/baku/.config XDG_CACHE_HOME=/home/baku/.cache \
    BLOOD_CACHE_DIR=/var/lib/baku/blood-cache LIBRARY_PATH=/opt/baku/lib \
    BAKU_RUNTIME_DIR=/home/baku/run \
    BAKU_STATE_DIR=/var/lib/baku TMPDIR=/tmp \
    ${cycles_worker_bin:+BA_CYCLES_WORKER="$cycles_worker_bin"} \
    ${shared_cache:+BAKU_SHARED_CACHE_DIR="$shared_cache"} \
    ${cache_gb:+BAKU_FARM_CACHE_GB="$cache_gb"} \
    ${cluster_id:+BAKU_CLUSTER_ID="$cluster_id"} \
    ${cloud_provider:+BAKU_CLOUD_PROVIDER="$cloud_provider"} \
    ${cloud_region:+BAKU_CLOUD_REGION="$cloud_region"} \
    ${runpod_dc_id:+RUNPOD_DC_ID="$runpod_dc_id"} \
    /opt/baku/bin/ba worker join --token --ephemeral