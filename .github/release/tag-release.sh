#!/usr/bin/env bash
# tag-release.sh: verifies the workflow can push a tag (for check runs, pushes and deletes
# a throwaway v0.0.0-test-<run> tag). Runs git only, with hooks off.
. "$(dirname "$0")/lib.sh"

tag=$RELEASE_TAG
[[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-test-[0-9]+)?$ ]] || die "Unexpected tag $tag."
[ "$(git rev-parse HEAD)" = "$SHA" ] || die "The checkout is not the released commit $SHA."
git() { command git -c core.hooksPath=/dev/null "$@"; }

existing=$(git ls-remote origin "refs/tags/$tag" | cut -f1)
if [ -n "$existing" ]; then
  [ "$existing" = "$SHA" ] || die "Tag $tag already names $existing, not $SHA."
else
  git push -q origin "$SHA:refs/tags/$tag"
  [ "$(git ls-remote origin "refs/tags/$tag" | cut -f1)" = "$SHA" ] || die "Tag $tag did not land."
fi
if [ "${RELEASE_TAG_TEST:-}" = 1 ]; then
  git push -q origin ":refs/tags/$tag"
  [ -z "$(git ls-remote origin "refs/tags/$tag")" ] || die "Could not delete test tag $tag."
  echo "Verified tag push and deleted test tag $tag."
fi
