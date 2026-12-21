#!/usr/bin/env bash
# sign-macos.sh <build dir> <out dir>: signs the macOS CLI and SDK archives (their
# code signed ad hoc by the linker) with the Developer ID, hardened runtime and a secure
# timestamp, notarizes both together and writes the signed archives into <out dir> (Darkline's and
# Hex's sign-macos.sh, for a prefix of executables and libraries instead of an app):
#
#   baku-<version>-darwin-arm64.tar.xz   bin/ba (anomaly.baku.cli), bin/ba-daemon
#                                        (anomaly.baku.daemon, entitlements.plist), Blender's
#                                        Python (anomaly.baku.python, no entitlements) and
#                                        every Mach-O library under lib/; notarized, not stapled (bare
#                                        Mach-O files cannot hold a ticket; Gatekeeper finds the
#                                        ticket online, and curl downloads carry no quarantine)
#
#   baku-lib-<version>-darwin-arm64.tar.xz   lib/libba_ffi.dylib (anomaly.baku.ffi)
#
# Everything here is data: nothing from the build is ever run.
#
# Environment: RELEASE_VERSION, RELEASE_SIGNING_IDENTITY, RELEASE_KEYCHAIN, RELEASE_NOTARY_KEY
# (macos-credentials.sh), RELEASE_NOTARY_KEY_ID, RELEASE_NOTARY_ISSUER.
. "$(dirname "$0")/lib.sh"

build=$(cd "$1" && pwd)
out=$2
release=$(cd "$(dirname "$0")" && pwd)
archive=$(archive darwin-arm64)
PYTHON=lib/5.3/python/bin/python3.13
prefix=${archive%.tar.xz}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$out"

[ -f "$build/$archive" ] || die "The macOS build has no $archive."
tar -xJf "$build/$archive" -C "$work"
root="$work/$prefix"
[ "$(cd "$work" && ls)" = "$prefix" ] || die "$archive must hold exactly $prefix/."
[ -f "$root/bin/$CLI" ] && [ -f "$root/bin/$CLI-daemon" ] || die "$archive lacks bin/$CLI or bin/$CLI-daemon."

sign() {
  codesign --force --timestamp --options runtime --keychain "$RELEASE_KEYCHAIN" --sign "$RELEASE_SIGNING_IDENTITY" "$@"
}

# Every Mach-O file: thin arm64, inside bin/ or lib/. The executables are the two in bin/ and Python.
(cd "$root" && find . -type f -print0 | xargs -0 file | sed -n 's|^\./\([^:]*\): *Mach-O.*|\1|p' | LC_ALL=C sort) > "$work/macho"
[ -s "$work/macho" ] || die "$archive holds no Mach-O files."
while IFS= read -r file; do
  case "$file" in bin/"$CLI" | bin/"$CLI-daemon" | lib/*) ;; *) die "Unexpected code in $archive: $file" ;; esac
  [ "$(lipo -archs "$root/$file")" = arm64 ] || die "$file is not a thin arm64 Mach-O."
  if [ "${file#lib/}" = "$file" ]; then continue; fi
  # The one executable under lib/ is Blender's Python interpreter (WITH_PYTHON_INSTALL), by exact
  # path: a Blender or Python update comes back through review here.
  case "$(file -b "$root/$file")" in
    *executable*) [ "$file" = "$PYTHON" ] || die "Unexpected executable in lib/: $file" ;;
  esac
done < "$work/macho"
echo "Signing $(wc -l < "$work/macho" | tr -d ' ') Mach-O files."

# Libraries first, then the executables that load them.
grep '^lib/' "$work/macho" | grep -vxF "$PYTHON" | while IFS= read -r file; do sign "$root/$file" > /dev/null; done
# Hardened runtime, no entitlements: nothing in Baku runs it (bpy embeds Python in ba-daemon, the
# library starts no subprocess, and script.run is JavaScript); it ships because Blender installs it.
if grep -qxF "$PYTHON" "$work/macho"; then sign --identifier "$ID.python" "$root/$PYTHON"; fi
sign --identifier "$ID.daemon" --entitlements "$release/entitlements.plist" "$root/bin/$CLI-daemon"
sign --identifier "$ID.cli" "$root/bin/$CLI"
while IFS= read -r file; do
  codesign --verify --strict "$root/$file" || die "$file does not verify."
done < "$work/macho"

# Unpack separately. Only the thin SDK dylib can be signed; all other files must be text.
sdk_archive=$(lib_archive darwin-arm64)
sdk_prefix=${sdk_archive%.tar.xz}
sdk="$work/sdk/$sdk_prefix"
mkdir "$work/sdk" "$work/notarize"
tar -xJf "$build/$sdk_archive" -C "$work/sdk"
[ "$(ls -A "$work/sdk")" = "$sdk_prefix" ] && [ -d "$sdk" ] && [ ! -L "$sdk" ] || die "Invalid SDK prefix."
# Exactly seven regular files, with no links, devices or extra payload.
(cd "$sdk" && find . ! -type d -print0) > "$work/sdk-files"
count=0
while IFS= read -r -d '' file; do
  path="$sdk/$file"
  [ -f "$path" ] && [ ! -L "$path" ] && [ "$(stat -f %l "$path")" = 1 ] || die "Invalid SDK file: $file"
  case "$file" in
    ./lib/libba_ffi.dylib) ;;
    ./LICENSE | ./include/baku.h | ./lib/pkgconfig/baku.pc | \
    ./bindings/blood/baku.blood | ./bindings/blood/package.blood | ./bindings/blood/smoke.blood)
      [[ "$(file -b "$path")" == *text* ]] || die "Unexpected code in $sdk_archive: $file" ;;
    *) die "Unexpected file in $sdk_archive: $file" ;;
  esac
  count=$((count + 1))
done < "$work/sdk-files"
[ "$count" = 7 ] || die "Incomplete SDK."
dylib="$sdk/lib/libba_ffi.dylib"
[[ "$(file -b "$dylib")" = "Mach-O 64-bit dynamically linked shared library arm64"* ]] &&
  [ "$(lipo -archs "$dylib")" = arm64 ] || die "Expected a thin arm64 SDK dylib."
sign --identifier "$ID.ffi" "$dylib"
codesign --verify --strict "$dylib"

mv "$root" "$sdk" "$work/notarize/"
/usr/bin/ditto -c -k --sequesterRsrc "$work/notarize" "$work/notarize.zip"
result="$work/notary.json"
xcrun notarytool submit "$work/notarize.zip" --key "$RELEASE_NOTARY_KEY" --key-id "$RELEASE_NOTARY_KEY_ID" \
  --issuer "$RELEASE_NOTARY_ISSUER" --wait --timeout 45m --output-format json > "$result" || true
if [ "$(jq -r '.status // empty' "$result")" != Accepted ]; then
  cat "$result" >&2
  id=$(jq -r '.id // empty' "$result")
  [ -z "$id" ] || xcrun notarytool log "$id" --key "$RELEASE_NOTARY_KEY" --key-id "$RELEASE_NOTARY_KEY_ID" \
    --issuer "$RELEASE_NOTARY_ISSUER" >&2 || true
  die "Notarization of $archive and $sdk_archive was not accepted."
fi
echo "Notarized $archive and $sdk_archive ($(jq -r .id "$result"))."

for name in "$prefix" "$sdk_prefix"; do
  COPYFILE_DISABLE=1 tar -C "$work/notarize" --uid 0 --gid 0 --options xz:compression-level=9,xz:threads=0 -cJf "$out/$name.tar.xz" "$name"
done
ls -l "$out"