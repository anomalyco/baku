#!/usr/bin/env bash
# Publishes Baku's cli artifact to Anomaly's release service (https://anoma.ly/release) using the
# job's GitHub OIDC token, through its shared client, vendored as release-client.sh (as Hex's and
# Darkline's are), so nothing fetched at run time executes here (Darkline's release-service.sh).
#
#   release-service.sh publish <dist> <notes-url>
#
# Targets: CLI and SDK per platform, install (install.sh, so
# `curl -fsSL https://anoma.ly/release/baku/cli/stable/install | sh` works), install-ps1
# (install.ps1: `irm https://anoma.ly/release/baku/cli/stable/install-ps1 | iex`), and SHA256SUMS
# with its signatures, which both read.
#
# Environment: RELEASE (https://anoma.ly/release), RELEASE_VERSION, RELEASE_CHANNEL, PLATFORMS.
. "$(dirname "$0")/lib.sh"

: "${RELEASE:?Set RELEASE to the release service origin}"
: "${RELEASE_VERSION:?Set RELEASE_VERSION}"
channel=${RELEASE_CHANNEL:-dev}

case "$RELEASE" in
  https://anoma.ly/release) ;;
  *) die "RELEASE must be https://anoma.ly/release." ;;
esac

temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT HUP INT TERM
client() { RELEASE=$RELEASE bash "$(dirname "$0")/release-client.sh" "$@"; }

targets() {
  local platform
  for platform in $PLATFORMS; do
    echo "$platform=$(archive "$platform")"
    echo "lib-$platform=$(lib_archive "$platform")"
  done
  echo "install=install.sh"
  echo "install-ps1=install.ps1"
  echo "sha256sums=SHA256SUMS"
  [ ! -f "$1/SHA256SUMS.sig" ] || echo "sha256sums-sig=SHA256SUMS.sig"
  [ ! -f "$1/SHA256SUMS.sshsig" ] || echo "sha256sums-sshsig=SHA256SUMS.sshsig"
}

publish() {
  local dist=$1 notes_url=$2
  local args=() pair target name
  for pair in $(targets "$dist"); do
    target=${pair%%=*}
    name=${pair#*=}
    [ -f "$dist/$name" ] || die "Missing $dist/$name for cli/$target."
    args+=(--target "$target=$dist/$name")
  done
  jq -n --arg channel "$channel" --arg version "$RELEASE_VERSION" --arg notes_url "$notes_url" \
    '{channel: $channel, version: $version, notes_url: $notes_url, distributions: [{kind: "direct"}]}' > "$temporary/release.json"
  client publish --app "$APP" --artifact cli --release "$temporary/release.json" \
    --out "$dist/manifest.json" --verify-downloads "${args[@]}"
}

case "${1:-}" in
  publish)
    [ $# -eq 3 ] || die "Usage: $0 publish <dist> <notes-url>"
    publish "$2" "$3"
    ;;
  *) die "Usage: $0 publish <dist> <notes-url>" ;;
esac