#!/usr/bin/env bash
# sign-macos.sh <build dir> <out dir>: signs the macOS CLI and SDK archives (their
# code signed ad hoc by the linker) with the Developer ID, hardened runtime and a secure
# timestamp, notarizes both together and writes the signed archives into <out dir> (Darkline's and
# Hex's sign-macos.sh, for a prefix of executables and libraries instead of an app):
#
#   baku-<version>-darwin-arm64.tar.xz   bin/ba (anomaly.baku.cli), bin/ba-daemon
#                                        (anomaly.baku.daemon, entitlements.plist), the
#                                        standalone Cycles worker lib/cycles/ba-cycles-worker
#                                        (anomaly.baku.cycles, entitlements.plist), optional
#                                        side-by-side Blood worker lib/cycles/ba-blood-cycles-worker
#                                        (anomaly.baku.blood-cycles, entitlements.plist), and
#                                        every Mach-O library under lib/; notarized, not stapled (bare
#                                        Mach-O files cannot hold a ticket; Gatekeeper finds the
#                                        ticket online, and curl downloads carry no quarantine)
#
#   baku-lib-<version>-darwin-arm64.tar.xz   lib/libba_ffi.dylib (anomaly.baku.ffi) and the same
#                                            worker with its libraries under lib/cycles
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
WORKER=lib/cycles/ba-cycles-worker
BLOOD_WORKER=lib/cycles/ba-blood-cycles-worker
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

# Every Mach-O file: thin arm64, inside bin/ or lib/. The executables are the two in bin/ and
# the Cycles worker.
(cd "$root" && find . -type f -print0 | xargs -0 file | sed -n 's|^\./\([^:]*\): *Mach-O.*|\1|p' | LC_ALL=C sort) > "$work/macho"
[ -s "$work/macho" ] || die "$archive holds no Mach-O files."
while IFS= read -r file; do
  case "$file" in bin/"$CLI" | bin/"$CLI-daemon" | lib/*) ;; *) die "Unexpected code in $archive: $file" ;; esac
  [ "$(lipo -archs "$root/$file")" = arm64 ] || die "$file is not a thin arm64 Mach-O."
  if [ "${file#lib/}" = "$file" ]; then continue; fi
  # The executables under lib/ are the Cycles worker and optional Blood Cycles worker, by exact path.
  case "$(file -b "$root/$file")" in
    *executable*) [ "$file" = "$WORKER" ] || [ "$file" = "$BLOOD_WORKER" ] || die "Unexpected executable in lib/: $file" ;;
  esac
done < "$work/macho"
grep -qxF "$WORKER" "$work/macho" || die "$archive lacks $WORKER."
echo "Signing $(wc -l < "$work/macho" | tr -d ' ') Mach-O files."

# Libraries first, then the executables that load them.
while IFS= read -r file; do
  case "$file" in
    lib/*) [ "$file" = "$WORKER" ] || [ "$file" = "$BLOOD_WORKER" ] || sign "$root/$file" > /dev/null ;;
  esac
done < "$work/macho"
# The worker compiles OSL shaders with LLVM, as ba-daemon does.
sign --identifier "$ID.cycles" --entitlements "$release/entitlements.plist" "$root/$WORKER"
if grep -qxF "$BLOOD_WORKER" "$work/macho"; then
  sign --identifier "$ID.blood-cycles" --entitlements "$release/entitlements.plist" "$root/$BLOOD_WORKER"
fi
sign --identifier "$ID.daemon" --entitlements "$release/entitlements.plist" "$root/bin/$CLI-daemon"
sign --identifier "$ID.cli" "$root/bin/$CLI"
while IFS= read -r file; do
  codesign --verify --strict "$root/$file" || die "$file does not verify."
done < "$work/macho"

# Unpack separately. Only the thin SDK dylib and the code of lib/cycles (the worker and the
# dylibs in lib/cycles/lib) can be signed; all other files must be text or colour profiles.
sdk_archive=$(lib_archive darwin-arm64)
sdk_prefix=${sdk_archive%.tar.xz}
sdk="$work/sdk/$sdk_prefix"
mkdir "$work/sdk" "$work/notarize"
tar -xJf "$build/$sdk_archive" -C "$work/sdk"
[ "$(ls -A "$work/sdk")" = "$sdk_prefix" ] && [ -d "$sdk" ] && [ ! -L "$sdk" ] || die "Invalid SDK prefix."
# Exactly seven regular files and lib/cycles, with no links, devices or extra payload.
(cd "$sdk" && find . ! -type d -print0) > "$work/sdk-files"
count=0
: > "$work/sdk-macho"
while IFS= read -r -d '' file; do
  path="$sdk/$file"
  [ -f "$path" ] && [ ! -L "$path" ] && [ "$(stat -f %l "$path")" = 1 ] || die "Invalid SDK file: $file"
  case "$file" in
    ./lib/libba_ffi.dylib) ;;
    ./lib/cycles/*)
      # Plain names only: what a file may be is decided by its place, then by its content.
      [[ "$file" =~ ^[./0-9A-Za-z_+-]+$ ]] || die "Unexpected file name in $sdk_archive: $file"
      name=${file#./lib/cycles/}
      kind=$(file -b "$path")
      case "$name" in
        ba-cycles-worker | ba-blood-cycles-worker)
          [[ "$kind" == "Mach-O 64-bit executable arm64"* ]] || die "Unexpected code in $sdk_archive: $file" ;;
        lib/*.dylib)
          [[ "${name#lib/}" != */* && "$kind" == "Mach-O 64-bit dynamically linked shared library arm64"* ]] ||
            die "Unexpected code in $sdk_archive: $file" ;;
        colormanagement/* | license/*.txt | source/*.h | source/*.metal)
          case "$kind" in
            *Mach-O* | *executable*) die "Unexpected code in $sdk_archive: $file" ;;
            *text* | *color\ profile*) ;;
            *) die "Unexpected file in $sdk_archive: $file" ;;
          esac
          continue ;;
        *) die "Unexpected file in $sdk_archive: $file" ;;
      esac
      [ "$(lipo -archs "$path")" = arm64 ] || die "$file is not a thin arm64 Mach-O."
      printf '%s\n' "${file#./}" >> "$work/sdk-macho"
      continue ;;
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
# Both archives are packed from one lib: the worker ships in both or in neither.
if grep -qxF "$WORKER" "$work/macho"; then
  [ -e "$sdk/lib/cycles" ] || die "$sdk_archive lacks the Cycles worker that $archive ships."
elif [ -e "$sdk/lib/cycles" ]; then
  die "$archive lacks the Cycles worker that $sdk_archive ships."
fi
# Side-by-side Blood worker parity between CLI and SDK archives.
if grep -qxF "$BLOOD_WORKER" "$work/macho"; then
  grep -qxF "$BLOOD_WORKER" "$work/sdk-macho" || die "$sdk_archive lacks the Blood Cycles worker that $archive ships."
elif grep -qxF "$BLOOD_WORKER" "$work/sdk-macho"; then
  die "$archive lacks the Blood Cycles worker that $sdk_archive ships."
fi
# Libraries first, then the worker(s) that load them, as in the CLI archive.
if [ -e "$sdk/lib/cycles" ]; then
  grep -qxF "$WORKER" "$work/sdk-macho" || die "$sdk_archive has lib/cycles without ba-cycles-worker."
  while IFS= read -r file; do
    [ "$file" = "$WORKER" ] || [ "$file" = "$BLOOD_WORKER" ] || sign "$sdk/$file" > /dev/null
  done < "$work/sdk-macho"
  sign --identifier "$ID.cycles" --entitlements "$release/entitlements.plist" "$sdk/$WORKER"
  if grep -qxF "$BLOOD_WORKER" "$work/sdk-macho"; then
    sign --identifier "$ID.blood-cycles" --entitlements "$release/entitlements.plist" "$sdk/$BLOOD_WORKER"
  fi
  while IFS= read -r file; do
    codesign --verify --strict "$sdk/$file" || die "$file does not verify."
  done < "$work/sdk-macho"
fi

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