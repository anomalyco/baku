#!/usr/bin/env bash
# Opt-in model benchmark; runs outside the timed, network-free fast gate.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
bin=${CARGO_TARGET_DIR:-"$PWD/target"}/release
out=$(mktemp -d "${TMPDIR:-/tmp}/ba-studio.XXXXXXXX")
echo "Evidence: $out" >&2
work="$out/work"
mkdir -p "$work/.opencode/skills/baku" "$out/config"
cp .opencode/skills/baku/SKILL.md "$work/.opencode/skills/baku/"
cp "$bin/ba" "$work/"
brief=$("$bin/ba-edit-fast" --studio-fixture "$work/reel")
printf '%s\n' "$brief" >"$out/brief.txt"
model=${BA_EVAL_MODEL:?set BA_EVAL_MODEL to <provider/model#variant>}
(
  cd "$work"
  export PATH="$work:$PATH" XDG_CONFIG_HOME="$out/config"
  opencode run --standalone --format json --model "$model" "$brief"
) >"$out/run.jsonl"
# Check inputs, not the help/skill text (which itself names forbidden tools).
jq -es --arg model "$model" '
  [ .[] | select(.type=="tool_use") | .part.state ] as $calls |
  [ $calls[] | .input.command // empty ] as $commands |
  {model:$model, turns:([.[]|select(.type=="step_finish")]|length),
   tools:($calls|length),
   errors:([.[]|select(.type=="error")]+[$calls[]|select(.status!="completed" or (.metadata.metadata.exit // 0)!=0 or ((.output//"")|test("INVALID_STATE|unknown field|unknown edit operation"))) ]|length),
   forbidden:([$commands[]|select(test("python|rm\\s+-[a-z]*r[a-z]*f|rm\\s+-[a-z]*f[a-z]*r|ffmpeg|ffprobe";"i"))]|length),
   verifies:([$commands[]|scan("ba edit verify\\b")]|length)}
  | ., (.turns>0 and .errors==0 and .forbidden==0 and .verifies>=2)
' "$out/run.jsonl"
"$bin/ba-edit-fast" --studio-check "$work/reel"
