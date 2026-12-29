#!/usr/bin/env bash
# Download, SHA-256-verify, and extract the pinned Blood compiler from
# tools/blood-toolchain.toml into <dest-dir>. Never caches across runs.
#
# Usage: tools/ci-install-blood.sh <dest-dir> [--github-env]
set -euo pipefail

die() {
  printf 'ci-install-blood: %s\n' "$*" >&2
  exit 1
}

usage() {
  printf 'usage: %s <dest-dir> [--github-env]\n' "$0" >&2
  exit 2
}

dest_arg=""
write_github_env=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --github-env)
      write_github_env=1
      ;;
    -*)
      usage
      ;;
    *)
      [[ -z "$dest_arg" ]] || usage
      dest_arg="$1"
      ;;
  esac
  shift
done
[[ -n "$dest_arg" ]] || usage

if [[ "$write_github_env" == "1" && -z "${GITHUB_ENV:-}" ]]; then
  die "--github-env requires GITHUB_ENV to be set"
fi

here=$(cd "$(dirname "$0")" && pwd)
toolchain_file="$here/blood-toolchain.toml"
[[ -f "$toolchain_file" ]] || die "missing toolchain file: $toolchain_file"

version=""
linux_x86_64_sha256=""
linux_arm64_sha256=""
macos_arm64_sha256=""
windows_x86_64_sha256=""

re_blank='^[[:space:]]*(#.*)?$'
re_kv='^[[:space:]]*([a-z0-9_]+)[[:space:]]*=[[:space:]]*"([^"]*)"[[:space:]]*(#.*)?$'
while IFS= read -r line || [[ -n "$line" ]]; do
  line=${line%$'\r'}
  if [[ "$line" =~ $re_blank ]]; then
    continue
  fi
  if [[ ! "$line" =~ $re_kv ]]; then
    die "malformed line in $toolchain_file: $line"
  fi
  key="${BASH_REMATCH[1]}"
  val="${BASH_REMATCH[2]}"
  case "$key" in
    version)
      [[ -z "$version" ]] || die "duplicate key 'version' in $toolchain_file"
      version="$val"
      ;;
    linux_x86_64_sha256)
      [[ -z "$linux_x86_64_sha256" ]] || die "duplicate key 'linux_x86_64_sha256' in $toolchain_file"
      linux_x86_64_sha256="$val"
      ;;
    linux_arm64_sha256)
      [[ -z "$linux_arm64_sha256" ]] || die "duplicate key 'linux_arm64_sha256' in $toolchain_file"
      linux_arm64_sha256="$val"
      ;;
    macos_arm64_sha256)
      [[ -z "$macos_arm64_sha256" ]] || die "duplicate key 'macos_arm64_sha256' in $toolchain_file"
      macos_arm64_sha256="$val"
      ;;
    windows_x86_64_sha256)
      [[ -z "$windows_x86_64_sha256" ]] || die "duplicate key 'windows_x86_64_sha256' in $toolchain_file"
      windows_x86_64_sha256="$val"
      ;;
    *)
      die "unexpected key '$key' in $toolchain_file"
      ;;
  esac
done < "$toolchain_file"

re_semver='^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$'
re_sha256='^[0-9a-f]{64}$'
[[ "$version" =~ $re_semver ]] || die "invalid or missing version in $toolchain_file: '$version'"
[[ "$linux_x86_64_sha256" =~ $re_sha256 ]] || die "invalid or missing linux_x86_64_sha256 in $toolchain_file"
[[ "$linux_arm64_sha256" =~ $re_sha256 ]] || die "invalid or missing linux_arm64_sha256 in $toolchain_file"
[[ "$macos_arm64_sha256" =~ $re_sha256 ]] || die "invalid or missing macos_arm64_sha256 in $toolchain_file"
[[ "$windows_x86_64_sha256" =~ $re_sha256 ]] || die "invalid or missing windows_x86_64_sha256 in $toolchain_file"

case "$(uname -s):$(uname -m)" in
  Linux:x86_64)
    target="linux-x86_64"
    expected_sha256="$linux_x86_64_sha256"
    ;;
  Linux:aarch64|Linux:arm64)
    target="linux-arm64"
    expected_sha256="$linux_arm64_sha256"
    ;;
  Darwin:arm64)
    target="macos-arm64"
    expected_sha256="$macos_arm64_sha256"
    ;;
  *)
    die "unsupported platform: $(uname -s) $(uname -m)"
    ;;
esac

archive="blood-${version}-${target}.tar.gz"
url="https://github.com/anomalyco/blood/releases/download/v${version}/${archive}"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

curl --proto '=https' --tlsv1.2 -fsSL --retry 3 -o "$tmp/$archive" "$url"

case "$target" in
  linux-x86_64|linux-arm64)
    printf '%s  %s\n' "$expected_sha256" "$tmp/$archive" | sha256sum -c - >&2
    ;;
  macos-arm64)
    printf '%s  %s\n' "$expected_sha256" "$tmp/$archive" | shasum -a 256 -c - >&2
    ;;
esac

mkdir -p "$dest_arg"
dest=$(cd "$dest_arg" && pwd)
tar -xzf "$tmp/$archive" -C "$dest"
chmod -R go-w "$dest"

blood_bin="$dest/blood"
[[ -x "$blood_bin" ]] || die "extracted archive did not contain executable $blood_bin"

got_version=$("$blood_bin" --version)
first_line=$(printf '%s\n' "$got_version" | sed -n '1p')
case "$first_line" in
  "blood ${version}" | "blood ${version} "* | "blood ${version}"$'\t'*) ;;
  *) die "expected '$blood_bin --version' to report 'blood ${version}', got '$got_version'" ;;
esac
printf '%s\n' "$first_line" >&2

if [[ "$write_github_env" == "1" ]]; then
  case "$blood_bin" in
    *$'\n'* | *$'\r'*) die "destination path must not contain newlines" ;;
  esac
  printf 'BLOOD=%s\n' "$blood_bin" >> "$GITHUB_ENV"
fi

printf '%s\n' "$blood_bin"
