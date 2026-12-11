#!/usr/bin/env bash
# check-old-name.sh [--root DIR]: no blender-agent, blender_agent or BLENDER_AGENT (any case) in the
# tracked files outside tools/old-name-allowlist.txt (which names them, so it is not searched);
# exit 1 with every line that is, else 0.
# Allowlist lines: <path glob> :: <line regex, extended; * = any line> :: <reason>
set -euo pipefail
root=$(git rev-parse --show-toplevel)
[ "${1:-}" != --root ] || root=$2
allow=$root/tools/old-name-allowlist.txt
globs=(); regexes=()
if [ -f "$allow" ]; then
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in ''|'#'*) continue ;; esac
    globs+=("$(sed 's/ :: .*//' <<<"$line")")
    regexes+=("$(sed 's/^[^:]* :: //; s/ :: .*//' <<<"$line")")
  done < "$allow"
fi
bad=0
while IFS= read -r hit; do
  path=${hit%%:*}; rest=${hit#*:}; text=${rest#*:}
  ok=0
  for i in "${!globs[@]}"; do
    # shellcheck disable=SC2053 # the glob is a pattern
    [[ $path == ${globs[i]} ]] || continue
    if [ "${regexes[i]}" = '*' ] || grep -qE -- "${regexes[i]}" <<<"$text"; then ok=1; break; fi
  done
  [ $ok = 1 ] || { echo "$hit"; bad=1; }
done < <(git -C "$root" grep -n -I -i -E 'blender[-_]agent' -- ':!tools/old-name-allowlist.txt' || true)
if [ $bad = 1 ]; then
  echo "check-old-name: the lines above use blender-agent's name: rename them (Baku, baku, BAKU_) or allowlist them in tools/old-name-allowlist.txt with a reason" >&2
  exit 1
fi