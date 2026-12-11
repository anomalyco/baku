#!/usr/bin/env bash
# sign-checksums.sh <dist>: signs <dist>/SHA256SUMS with the release's ed25519 key,
# RELEASE_SIGNING_KEY (PEM), into SHA256SUMS.sig (the raw 64-byte signature, for OpenSSL 3) and
# SHA256SUMS.sshsig (for ssh-keygen -Y verify), which install.sh checks with the public key in
# signing.pub, as Hex's installer checks its Linux signatures
# (Hex's sign-linux.sh). One signature covers every file, since SHA256SUMS names them all. The
# signature is checked against signing.pub first, so a mismatched key fails the run before
# anything publishes. Without a key and signing.pub the release is unsigned; with only one of
# them it fails, since install.sh would then refuse the release or not check it.
. "$(dirname "$0")/lib.sh"

dist=$(posix "$1")
public="$(cd "$(dirname "$0")" && pwd)/signing.pub"
if [ -z "${RELEASE_SIGNING_KEY:-}" ] && [ ! -f "$public" ]; then
  echo "SHA256SUMS is not signed: there is no RELEASE_SIGNING_KEY and no .github/release/signing.pub." >> "${GITHUB_STEP_SUMMARY:-/dev/stderr}"
  exit 0
fi
[ -n "${RELEASE_SIGNING_KEY:-}" ] || die "signing.pub is committed, so install.sh requires SHA256SUMS.sig; add RELEASE_SIGNING_KEY to the release environment."
[ -f "$public" ] || die "RELEASE_SIGNING_KEY is set but .github/release/signing.pub is missing; commit its public key."
temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
(umask 077 && printf '%s\n' "$RELEASE_SIGNING_KEY" > "$temporary/key.pem")
openssl pkeyutl -sign -rawin -inkey "$temporary/key.pem" -in "$dist/SHA256SUMS" -out "$dist/SHA256SUMS.sig" ||
  die "Could not sign SHA256SUMS with RELEASE_SIGNING_KEY."
[ "$(wc -c < "$dist/SHA256SUMS.sig" | tr -d ' ')" = 64 ] || die "The signature of SHA256SUMS is not 64 bytes."
openssl pkeyutl -verify -rawin -pubin -inkey "$public" -in "$dist/SHA256SUMS" -sigfile "$dist/SHA256SUMS.sig" > /dev/null ||
  die "RELEASE_SIGNING_KEY does not match signing.pub, the key install.sh trusts."
# The same signature for ssh-keygen -Y verify (OpenSSH 8.1 and later, which stock macOS has
# where its LibreSSL can't check ed25519): an SSHSIG over SHA256SUMS, made with the same key.
# Format: OpenSSH's PROTOCOL.sshsig; namespace the app's id.
u32() { printf "\\$(printf %03o $(($1 >> 24 & 255)))\\$(printf %03o $(($1 >> 16 & 255)))\\$(printf %03o $(($1 >> 8 & 255)))\\$(printf %03o $(($1 & 255)))"; }
string() { u32 "$(wc -c < "$1" | tr -d ' ')"; cat "$1"; } # an SSH string from a file
text() { printf '%s' "$1" > "$temporary/t"; string "$temporary/t"; }
openssl pkey -pubin -in "$public" -outform DER | tail -c 32 > "$temporary/pub"
{ text ssh-ed25519; string "$temporary/pub"; } > "$temporary/pubkey"
openssl dgst -sha512 -binary "$dist/SHA256SUMS" > "$temporary/hash"
{ printf SSHSIG; text "$ID"; text ""; text sha512; string "$temporary/hash"; } > "$temporary/signed"
openssl pkeyutl -sign -rawin -inkey "$temporary/key.pem" -in "$temporary/signed" -out "$temporary/sig" || die "Could not make the SSH signature."
{ text ssh-ed25519; string "$temporary/sig"; } > "$temporary/sigblob"
{ printf SSHSIG; u32 1; string "$temporary/pubkey"; text "$ID"; text ""; text sha512; string "$temporary/sigblob"; } > "$temporary/sshsig"
{
  echo "-----BEGIN SSH SIGNATURE-----"
  openssl base64 -A -in "$temporary/sshsig" | fold -w 70
  echo
  echo "-----END SSH SIGNATURE-----"
} > "$dist/SHA256SUMS.sshsig"
if command -v ssh-keygen > /dev/null; then
  printf 'release namespaces="%s" ssh-ed25519 %s\n' "$ID" "$(openssl base64 -A -in "$temporary/pubkey")" > "$temporary/signers"
  ssh-keygen -Y verify -f "$temporary/signers" -I release -n "$ID" -s "$dist/SHA256SUMS.sshsig" < "$dist/SHA256SUMS" > /dev/null ||
    die "ssh-keygen doesn't accept SHA256SUMS.sshsig."
fi
echo "Signed SHA256SUMS ($(sha256 "$dist/SHA256SUMS" | cut -c1-64)): SHA256SUMS.sig and SHA256SUMS.sshsig."
