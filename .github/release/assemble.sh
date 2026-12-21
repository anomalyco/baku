#!/usr/bin/env bash
# assemble.sh <in> <dist>: gathers the release files from the verified artifacts in <in>/<name>/
# into <dist>, refusing any file that is not a release file of RELEASE_VERSION or that two
# artifacts both hold (Darkline's and Hex's assemble.sh), then writes install.sh and install.ps1
# (render-install.sh) and <dist>/SHA256SUMS over everything. PLATFORMS names the platforms this
# release holds (default: lib.sh's, every one); a dev or check release may lack macOS while its
# signing is pending, a stable one never (the workflow decides). The build artifacts' own
# SHA256SUMS are skipped. publish signs SHA256SUMS (sign-checksums.sh).
. "$(dirname "$0")/lib.sh"

in=$(posix "$1")
dist=$(posix "$2")
files=()
for platform in $PLATFORMS; do
  files+=("$(archive "$platform")" "$(lib_archive "$platform")")
done
mkdir -p "$dist"
for file in "$in"/*/*; do
  name=$(basename "$file")
  [ "$name" = SHA256SUMS ] && continue
  known=false
  for release in "${files[@]}"; do [ "$name" != "$release" ] || known=true; done
  $known || die "$name is not a release file of $NAME $RELEASE_VERSION ($PLATFORMS)."
  [ ! -e "$dist/$name" ] || die "Two artifacts hold $name."
  cp "$file" "$dist/$name"
done
for release in "${files[@]}"; do
  [ -f "$dist/$release" ] || die "The release lacks $release."
done
bash "$(dirname "$0")/render-install.sh" "$dist/install.sh"
bash "$(dirname "$0")/render-install.sh" "$dist/install.ps1"
sums=$(mktemp)
(cd "$dist" && find . -type f ! -name SHA256SUMS ! -name SHA256SUMS.sig ! -name SHA256SUMS.sshsig | sed 's|^\./||' | LC_ALL=C sort | while IFS= read -r file; do sha256 "$file"; done) > "$sums"
chmod 644 "$sums"
mv "$sums" "$dist/SHA256SUMS"
(cd "$dist" && ls -l && cat SHA256SUMS) | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}"