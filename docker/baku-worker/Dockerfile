# syntax=docker/dockerfile:1
# Build with the repository root as context. Only the release trust anchor
# and the entrypoint come from the checkout; both executables ship together.
FROM debian:trixie-slim AS verify
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl jq openssl zstd \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /verify
COPY .github/release/signing.pub ./
COPY tools/ci-install-blood.sh tools/blood-toolchain.toml ./tools/
ARG BAKU_CHANNEL=stable
ARG BAKU_VERSION
RUN <<'VERIFY'
set -eu
test "$(dpkg --print-architecture)" = amd64
case "$BAKU_CHANNEL" in
    stable) ver_re='\A[0-9]+\.[0-9]+\.[0-9]+\z' ;;
    dev)    ver_re='\A0\.0\.0-dev-[0-9]+\z' ;;
    *)      echo "BAKU_CHANNEL must be stable or dev" >&2; exit 1 ;;
esac
: "${BAKU_VERSION:?set BAKU_VERSION to the exact home version}"

# As in ba-cli/src/update/release.rs the channel is only a locator. Rebuild
# each content-addressed path on the fixed origin; never follow a redirect.
download() {
    status=$(curl --disable --proto '=https' --silent --show-error --fail \
        --connect-timeout 15 --max-time 900 --max-filesize "$2" \
        --output "$1" --write-out '%{http_code}' "https://anoma.ly/release/baku/$3")
    test "$status" = 200
}
download manifest.json 1048576 "cli/$BAKU_CHANNEL.json"
jq -es --arg channel "$BAKU_CHANNEL" --arg version "$BAKU_VERSION" --arg re "$ver_re" '
    length == 1 and (.[0] |
        .schema == 1 and .app == "baku" and .artifact == "cli" and .channel == $channel and
        .release.version == $version and ($version | length <= 100 and test($re)))
' manifest.json >/dev/null

artifact() {
    name=$2
    sha=$(jq -er --arg id "$1" --arg name "$name" --argjson limit "$3" '
        .release.targets[$id] |
        select((.size | type == "number" and floor == . and . > 0 and . <= $limit) and
               (.sha256 | test("\\A[a-f0-9]{64}\\z")) and
               .url == "/release/baku/files/\(.sha256)/\($name)") | .sha256
    ' manifest.json)
    size=$(jq -er --arg id "$1" '.release.targets[$id].size' manifest.json)
    if [ "$1" = linux-x64 ]; then
        awk -v name="$name" -v sha="$sha" '
            $2 == name { count++; valid = ($0 == sha "  " name) }
            END { exit !(count == 1 && valid) }
        ' SHA256SUMS
    fi
    download "$name" "$size" "files/$sha/$name"
    test "$(stat -c %s "$name")" = "$size"
    printf '%s  %s\n' "$sha" "$name" | sha256sum --check --strict --status
}

artifact sha256sums SHA256SUMS 1048576
artifact sha256sums-sig SHA256SUMS.sig 64
openssl pkeyutl -verify -rawin -pubin -inkey signing.pub -in SHA256SUMS -sigfile SHA256SUMS.sig
archive="baku-$BAKU_VERSION-linux-x64.tar.zst"
artifact linux-x64 "$archive" 4294967296
mkdir /opt/baku
tar --zstd --extract --file="$archive" --directory=/opt/baku \
    --strip-components=1 --no-same-owner "baku-$BAKU_VERSION-linux-x64"
chmod -R a+rX,go-w /opt/baku
VERIFY
# Install the repo-pinned, SHA-256-verified Blood compiler so workers can
# natively compile portable/cross-ABI P2P extension bundles on demand.
RUN bash ./tools/ci-install-blood.sh /opt/blood && chmod -R a+rX,go-w /opt/blood

FROM debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates clang fonts-dejavu-core libatomic1 libc6-dev libdrm2 libegl1 \
        libfontconfig1 libglvnd0 libgomp1 libstdc++6 libvulkan1 libxext6 lld zlib1g \
    && rm -rf /var/lib/apt/lists/*
# Split /opt/baku into parallel layers so cloud hosts pull concurrently and cache the Cycles worker/kernels across Blood-only updates.
COPY --from=verify /opt/baku/lib/cycles /opt/baku/lib/cycles
COPY --from=verify /opt/baku/lib/edit /opt/baku/lib/edit
COPY --from=verify /opt/baku/lib/license /opt/baku/lib/license
COPY --from=verify /opt/baku/LICENSE /opt/baku/LICENSE
COPY --from=verify /opt/baku/THIRD_PARTY_NOTICES.md /opt/baku/THIRD_PARTY_NOTICES.md
COPY --from=verify /opt/baku/skills /opt/baku/skills
COPY --from=verify /opt/baku/bindings /opt/baku/bindings
COPY --from=verify /opt/baku/bin /opt/baku/bin
COPY --from=verify /opt/blood /opt/blood
COPY --chmod=0555 docker/baku-worker/entrypoint.sh /usr/local/bin/baku-worker

# Pin a GPU backend, including on hosts where the assigned minor isn't 0.
# A failed contained probe must never buy CPU-only capacity.
ARG BAKU_DEVICE=OPTIX
# Select the default Cycles worker implementation ('cycles' or 'blood').
# The /opt/baku/lib/cycles layer carries ba-blood-cycles-worker automatically
# whenever present in the release archive.
ARG BAKU_CYCLES_WORKER=cycles
RUN <<'POLICY'
set -eu
case "$BAKU_DEVICE" in OPTIX|CUDA) ;; *) exit 1 ;; esac
case "$(printf '%s' "$BAKU_CYCLES_WORKER" | tr '[:upper:]' '[:lower:]')" in
    cycles|blood|blood-cycles) ;;
    *) echo "BAKU_CYCLES_WORKER must be cycles or blood" >&2; exit 1 ;;
esac
install -d -m 0755 /home/baku/.config/baku
install -d -m 0700 -o 10001 -g 10001 /home/baku/run /home/baku/.cache /var/lib/baku /var/lib/baku/blood-cache
printf '{"relay":true,"mdns":false,"device":"%s"}\n' "$BAKU_DEVICE" \
    > /home/baku/.config/baku/farm-policy.json
POLICY

ARG BAKU_VERSION
LABEL org.opencontainers.image.version="${BAKU_VERSION}"
ENV HOME=/home/baku PATH=/opt/baku/bin:/opt/blood:/usr/bin:/bin \
    NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility \
    BAKU_CYCLES_WORKER="${BAKU_CYCLES_WORKER}"
USER 10001:10001
WORKDIR /home/baku
RUN <<'CHECK'
set -eu
test ! -e /opt/baku/lib/libba_ffi.so
test ! -e /opt/baku/bin/ba-daemon
test -s /opt/baku/LICENSE
test -s /opt/baku/THIRD_PARTY_NOTICES.md
test -x /opt/blood/blood
blood --version >/dev/null
command -v clang >/dev/null
command -v lld >/dev/null
command -v cc >/dev/null
test -s /opt/baku/bindings/blood/baku.blood
test -x /opt/baku/lib/cycles/ba-cycles-worker
if [ -e /opt/baku/lib/cycles/ba-blood-cycles-worker ]; then
    test -x /opt/baku/lib/cycles/ba-blood-cycles-worker
fi
missing=$(env -u LD_LIBRARY_PATH ldd \
    /opt/baku/bin/ba \
    /opt/baku/lib/cycles/ba-cycles-worker \
    /opt/blood/blood \
    | awk '/not found/ { print $1 }' | sort -u | tr '\n' ' ')
if [ -n "$missing" ]; then
    echo "Missing shared libraries in worker image: $missing" >&2
    exit 1
fi
case "$(printf '%s' "$BAKU_CYCLES_WORKER" | tr '[:upper:]' '[:lower:]')" in
    blood|blood-cycles)
        test -x /opt/baku/lib/cycles/ba-blood-cycles-worker || {
            echo 'BAKU_CYCLES_WORKER=blood requested, but /opt/baku/lib/cycles/ba-blood-cycles-worker is missing' >&2
            exit 1
        }
        ;;
esac
test -s /opt/baku/lib/cycles/colormanagement/config.ocio
kernels=/opt/baku/lib/cycles/lib
for kernel in "$kernels"/kernel_optix*.ptx.zst "$kernels"/kernel_compute_*.ptx.zst \
              "$kernels"/kernel_sm_*.cubin.zst; do
    test -s "$kernel"
done
version=$(ba --version)
case "$version" in *-dirty*) exit 1 ;; "ba $BAKU_VERSION "*) ;; *) exit 1 ;; esac
daemon=$(ba daemon serve --help)
printf '%s\n' "$daemon" | grep -Fxq "ba-daemon $BAKU_VERSION"
help=$(ba worker --help)
printf '%s\n' "$help" | grep -Fq 'ba worker join --token --ephemeral' || {
    echo 'Stable Baku lacks disposable worker support' >&2
    exit 1
}
CHECK

ENTRYPOINT ["/usr/local/bin/baku-worker"]
