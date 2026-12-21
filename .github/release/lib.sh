# shellcheck shell=bash
# Shared helpers for the release scripts. Sourced, never executed (Darkline's and Hex's).
#
# .github/release/ and .github/workflows/release.yml are the security boundary for releases
# (CODEOWNERS and a ruleset protect .github/; the release environment allows only dev). Jobs that
# hold a secret check out only this directory, and run only these scripts, on verified artifacts
# that they treat as data: they never build or run repository code or the artifacts.

set -euo pipefail

die() {
  echo "::error::$*" >&2
  exit 1
}

sha256() {
  if command -v sha256sum > /dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi
}

posix() {
  if command -v cygpath > /dev/null; then cygpath -u "$1"; else printf '%s' "$1"; fi
}

# The product's names. APP is its folder on Anomaly's release service (registry/baku.json in
# anomalyco/release), CLI the executable on PATH (crates/ba-cli/Cargo.toml's [[bin]]).
# shellcheck disable=SC2034 # Used by the scripts that source this.
NAME=Baku
# shellcheck disable=SC2034
APP=baku
# shellcheck disable=SC2034
ID=anomaly.baku
# shellcheck disable=SC2034
CLI=ba
# The platforms a release holds (every one unless the workflow says fewer), and each one's archives.
PLATFORMS=${PLATFORMS:-linux-x64 darwin-arm64 windows-x64}

# archive <platform>: the release file of RELEASE_VERSION for <platform>. Linux is zstd; macOS is
# xz, the best compression its bsdtar reads (it has no zstd).
archive() {
  case "$1" in
    linux-*) echo "$APP-$RELEASE_VERSION-$1.tar.zst" ;;
    darwin-*) echo "$APP-$RELEASE_VERSION-$1.tar.xz" ;;
    windows-*) echo "$APP-$RELEASE_VERSION-$1.zip" ;;
    *) die "Unknown platform $1." ;;
  esac
}

lib_archive() {
  APP=$APP-lib archive "$1"
}
