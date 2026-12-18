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
test -r /home/baku/.config/baku/farm-policy.json
exec /usr/bin/env -i PATH=/opt/baku/bin:/usr/bin:/bin HOME=/home/baku \
    XDG_CONFIG_HOME=/home/baku/.config BAKU_RUNTIME_DIR=/home/baku/run \
    BAKU_STATE_DIR=/var/lib/baku TMPDIR=/tmp \
    /opt/baku/bin/ba worker join --token --ephemeral
