#!/bin/sh
set -eu
umask 077
ulimit -c 0

# No command overrides, ticket arguments, or trace of the bearer in env's
# argument list. Debian's /bin/sh passes the here-document through a pipe.
if [ "$#" -ne 0 ]; then
    echo 'baku-worker takes no arguments' >&2
    exit 64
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
test -r /home/baku/.config/baku/farm-policy.json
exec /usr/bin/env -i PATH=/opt/baku/bin:/usr/bin:/bin HOME=/home/baku \
    XDG_CONFIG_HOME=/home/baku/.config BAKU_RUNTIME_DIR=/home/baku/run \
    BAKU_STATE_DIR=/var/lib/baku TMPDIR=/tmp \
    ${shared_cache:+BAKU_SHARED_CACHE_DIR="$shared_cache"} \
    ${cache_gb:+BAKU_FARM_CACHE_GB="$cache_gb"} \
    /opt/baku/bin/ba worker join --token --ephemeral
