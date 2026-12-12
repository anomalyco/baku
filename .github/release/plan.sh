#!/usr/bin/env bash
# plan.sh: decides what this run builds and where it publishes, from the event, the ref and the
# v* tags, and writes the plan to $GITHUB_OUTPUT (Darkline's and Hex's):
#
#   check  a dispatch from dev or no-python: builds, signs and verifies as dev without publishing;
#          on dev, its last job pushes and deletes a throwaway tag.
#   dev    a dispatch from dev: 0.0.0-dev-<run number> on the release service's dev channel
#          (reruns add .<attempt>).
#   stable a dispatch from dev: the latest vX.Y.Z tag bumped by BUMP (or Cargo.toml's
#          [workspace.package] version before the first tag), published to the release service
#          and mirrored to GitHub Releases. Tags never trigger releases; the last job tags
#          v<version> after everything published.
#
# Environment: EVENT, REF_NAME, REF_TYPE, CHANNEL, BUMP, SHA, GITHUB_SHA, GITHUB_REPOSITORY,
# GITHUB_RUN_NUMBER, GITHUB_RUN_ATTEMPT, GH_TOKEN.
. "$(dirname "$0")/lib.sh"

[ -n "$SHA" ] && [ "$SHA" = "${GITHUB_SHA:-}" ] || die "The checked-out commit $SHA is not this run's commit ${GITHUB_SHA:-}."
if [ "$REF_TYPE" = branch ] && [ "$REF_NAME" = dev ]; then
  :
elif [ "$REF_TYPE" = branch ] && [ "$REF_NAME" = no-python ] && [ "$CHANNEL" = check ]; then
  :
else
  die "Releases run from dev (or check from no-python), not $CHANNEL on $REF_TYPE $REF_NAME."
fi
[ "$EVENT" = workflow_dispatch ] || die "Releases are dispatched by hand, not run on $EVENT."

base=$(awk '/^\[workspace\.package\]/ { p = 1; next } /^\[/ { p = 0 } p && /^version = "/ { gsub(/^version = "|"$/, ""); print; exit }' Cargo.toml)
semver='^[0-9]+\.[0-9]+\.[0-9]+$'
[[ "$base" =~ $semver ]] || die "Cargo.toml's [workspace.package] version must be X.Y.Z, not '$base'."

latest=$(gh api "repos/$GITHUB_REPOSITORY/git/matching-refs/tags/v" --paginate --jq '.[].ref' 2>/dev/null |
  sed -n 's|^refs/tags/v||p' | grep -E "$semver" | sort -t. -k1,1n -k2,2n -k3,3n | tail -1 || true)

bump() {
  local major minor patch
  IFS=. read -r major minor patch <<< "$1"
  case "$2" in
    patch) echo "$major.$minor.$((patch + 1))" ;;
    minor) echo "$major.$((minor + 1)).0" ;;
    major) echo "$((major + 1)).0.0" ;;
    *) die "Unknown bump $2." ;;
  esac
}

dev_version="0.0.0-dev-$GITHUB_RUN_NUMBER"
if [ "${GITHUB_RUN_ATTEMPT:-1}" != 1 ]; then dev_version="$dev_version.$GITHUB_RUN_ATTEMPT"; fi

notes=""
case "$CHANNEL" in
  stable)
    if [ -n "$latest" ]; then
      version=$(bump "$latest" "${BUMP:-patch}")
    else
      version=$base
    fi
    tag="v$version"
    tagged=$(gh api "repos/$GITHUB_REPOSITORY/commits/$tag" --jq .sha 2>/dev/null || true)
    if [ -n "$tagged" ] && [ "$tagged" != "$SHA" ]; then
      die "$tag is already tagged at $tagged."
    fi
    release_channel=stable
    release_version=$version
    notes_url="https://github.com/$GITHUB_REPOSITORY/releases/tag/$tag"
    [ ! -f "changelog/$version.md" ] || notes="changelog/$version.md"
    ;;
  dev | check)
    release_channel=dev
    release_version=$dev_version
    tag="v$dev_version"
    notes_url="https://github.com/$GITHUB_REPOSITORY/commit/$SHA"
    if [ "$CHANNEL" = check ]; then
      tag="v0.0.0-test-$GITHUB_RUN_NUMBER"
    fi
    ;;
  *) die "Unknown channel $CHANNEL." ;;
esac

{
  echo "sha=$SHA"
  echo "channel=$CHANNEL"
  echo "tag=$tag"
  echo "notes=$notes"
  echo "notes-url=$notes_url"
  echo "service=https://anoma.ly/release"
  echo "release-channel=$release_channel"
  echo "release-version=$release_version"
} >> "$GITHUB_OUTPUT"
echo "Releasing $SHA ($CHANNEL) as $release_channel $release_version (latest tag: ${latest:-none})." >> "${GITHUB_STEP_SUMMARY:-/dev/null}"