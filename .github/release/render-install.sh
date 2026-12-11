#!/usr/bin/env bash
# render-install.sh <out>: writes install.sh (beside this) to <out> with the product's names, its
# folder on Anomaly's release service (release-service.sh publishes there), its GitHub
# repository (GITHUB_REPOSITORY, else the origin remote) and, when .github/release/signing.pub
# exists, the release key it checks SHA256SUMS.sig (OpenSSL) and SHA256SUMS.sshsig (ssh-keygen)
# with (Darkline's).
. "$(dirname "$0")/lib.sh"

release=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$release/../.." && pwd)
repo=${GITHUB_REPOSITORY:-$(git -C "$root" remote get-url origin 2> /dev/null | sed -E 's#^(git@|https://)github\.com[:/]##; s#\.git$##')}
[[ "$repo" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || die "Set GITHUB_REPOSITORY to owner/name, not '$repo'."
key= ssh=
if [ -f "$release/signing.pub" ]; then
  key=$(grep -v -- '-----' "$release/signing.pub" | tr -d '\r\n ')
  [[ "$key" =~ ^[A-Za-z0-9+/=]+$ ]] || die "signing.pub is not a PEM public key."
  # The same key as ssh-keygen writes it (for its allowed signers): the last 32 bytes of the PEM's
  # DER are the ed25519 key. openssl base64 works with LibreSSL too.
  ssh=$({ printf '\0\0\0\x0bssh-ed25519\0\0\0\x20'; printf '%s' "$key" | openssl base64 -d -A | tail -c 32; } | openssl base64 -A)
  [ "${#ssh}" = 68 ] || die "signing.pub is not an ed25519 key."
fi
service="https://anoma.ly/release/$APP"
sed -e "s|@NAME@|$NAME|g" -e "s|@APP@|$APP|g" -e "s|@ID@|$ID|g" -e "s|@CLI@|$CLI|g" -e "s|@REPO@|$repo|g" \
  -e "s|@SERVICE@|$service|g" -e "s|@SIGNING_KEY@|$key|g" -e "s|@SSH_KEY@|$ssh|g" \
  "$release/install.sh" > "$1.next"
chmod 755 "$1.next"
mv "$1.next" "$1"