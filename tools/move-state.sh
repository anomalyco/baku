#!/usr/bin/env bash
# move-state.sh [--dry-run] [--check CMD]...: move a user's blender-agent state to Baku's places, once,
# after Baku is released and before it is installed (Baku reads no old name and no old folder):
#   ~/.blender-agent                -> ~/.baku                  sessions, logs, GPU slot locks and queue, shader cache
#   $XDG_CONFIG_HOME/blender-agent  -> $XDG_CONFIG_HOME/baku    (default ~/.config): config.json, keys unchanged
#   $XDG_STATE_HOME/blender-agent   -> $XDG_STATE_HOME/baku     (default ~/.local/state)
# then the install dirs ~/opt/blender-agent -> ~/opt/baku and ~/opt/blender-agent-lib* -> ~/opt/baku-lib*
# (.prev and tagged copies too), and links in ~/.local/bin that pointed into them.
#
# It moves nothing, and says why, while any ba-daemon is alive (a true zombie is not; a process whose
# leader exited while other threads still run is), while one of ~/.blender-agent's GPU slot locks or
# queue tickets is held, while a --check CMD fails (a team's own GPU token check, say), or when any
# destination already exists. It stops nothing.
set -euo pipefail

dry=0
checks=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) dry=1 ;;
    --check) [ $# -ge 2 ] || { echo "move-state: --check needs a command" >&2; exit 2; }; checks+=("$2"); shift ;;
    -h|--help) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "move-state: unknown argument '$1'" >&2; exit 2 ;;
  esac
  shift
done

# The process name to look for; tests set it to a name only their own processes have.
daemon=${MOVE_STATE_DAEMON_NAME:-ba-daemon}
config=${XDG_CONFIG_HOME:-$HOME/.config}
state=${XDG_STATE_HOME:-$HOME/.local/state}
moves=(
  "$HOME/.blender-agent" "$HOME/.baku"
  "$config/blender-agent" "$config/baku"
  "$state/blender-agent" "$state/baku"
  "$HOME/opt/blender-agent" "$HOME/opt/baku"
)
for lib in "$HOME"/opt/blender-agent-lib*; do
  [ -e "$lib" ] || [ -L "$lib" ] || continue
  moves+=("$lib" "$HOME/opt/baku-lib${lib#"$HOME"/opt/blender-agent-lib}")
done

# Live daemons: on Linux every task of the process counts, so a leader that exited (state Z) with
# threads still running is live, and only a process whose every task is Z is a true zombie.
live_daemons() {
  if [ -d /proc/self/task ]; then
    local pid stat state
    for pid in $(pgrep -x "$daemon" || true); do
      for stat in /proc/"$pid"/task/*/stat; do
        state=$(sed 's/^.*) //' "$stat" 2>/dev/null | cut -d' ' -f1) || continue
        if [ -n "$state" ] && [ "$state" != Z ]; then echo "$pid"; break; fi
      done
    done
  else
    ps -A -o pid=,stat=,comm= | awk -v name="$daemon" '{ c = $3; sub(".*/", "", c) } c == name && $2 !~ /Z/ { print $1 }'
  fi
}

# Whether someone holds an flock on the file (the GPU slots and queue tickets are flocks).
held() {
  if command -v flock >/dev/null 2>&1; then
    flock -n -E 75 "$1" true 2>/dev/null; [ $? -eq 75 ]
  else
    ! python3 -I -c 'import fcntl, sys; fcntl.flock(open(sys.argv[1]), fcntl.LOCK_EX | fcntl.LOCK_NB)' "$1" 2>/dev/null
  fi
}

refusals=()
live=$(live_daemons | tr '\n' ' ')
[ -z "$live" ] || refusals+=("live $daemon processes: $live")
for lock in "$HOME"/.blender-agent/gpu-slot-*.lock "$HOME"/.blender-agent/gpu-slot-queue/*.ticket; do
  [ -f "$lock" ] || continue
  if held "$lock"; then refusals+=("GPU slot lock held: $lock"); fi
done
for check in "${checks[@]+"${checks[@]}"}"; do
  bash -c "$check" >/dev/null 2>&1 || refusals+=("check failed: $check")
done
for ((i = 0; i < ${#moves[@]}; i += 2)); do
  from=${moves[i]}; to=${moves[i + 1]}
  if { [ -e "$from" ] || [ -L "$from" ]; } && { [ -e "$to" ] || [ -L "$to" ]; }; then
    refusals+=("$to exists already (would receive $from)")
  fi
done
if [ ${#refusals[@]} -gt 0 ]; then
  echo "REFUSED, nothing moved:"
  printf '  %s\n' "${refusals[@]}"
  exit 1
fi

run() { if [ $dry = 1 ]; then echo "would: $*"; else "$@"; fi; }
moved=0
for ((i = 0; i < ${#moves[@]}; i += 2)); do
  from=${moves[i]}; to=${moves[i + 1]}
  [ -e "$from" ] || [ -L "$from" ] || continue
  run mkdir -p "$(dirname "$to")"
  run mv "$from" "$to"
  [ $dry = 1 ] || echo "moved $from -> $to"
  moved=$((moved + 1))
done

# Links in ~/.local/bin into an old install dir (ba -> ~/opt/blender-agent/bin/ba) follow the move.
for link in "$HOME"/.local/bin/*; do
  [ -L "$link" ] || continue
  target=$(readlink "$link")
  case "$target" in
    "$HOME"/opt/blender-agent-lib*) new=$HOME/opt/baku-lib${target#"$HOME"/opt/blender-agent-lib} ;;
    "$HOME"/opt/blender-agent/*) new=$HOME/opt/baku/${target#"$HOME"/opt/blender-agent/} ;;
    *) continue ;;
  esac
  run ln -sfn "$new" "$link"
  [ $dry = 1 ] || echo "relinked $link -> $new"
done
[ $moved -gt 0 ] || echo "nothing to move: no blender-agent state found"