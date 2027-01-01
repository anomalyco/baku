#!/usr/bin/env bash
# Relink the existing FFmpeg 8 SDK archives alongside Baku. No Blender shared
# library, Blender process, system ffmpeg executable or host codec search at runtime.
set -euo pipefail
root=${BAKU_EDIT_FFMPEG:?set BAKU_EDIT_FFMPEG to the Blender precompiled ffmpeg directory}
out=${1:?usage: tools/build-edit-codecs.sh output-directory}
mkdir -p "$out"
tmp=$(mktemp -d "$out/.media.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
# Keep the private export list in lockstep with the edit media loader.
media="$(dirname "${BASH_SOURCE[0]}")/../blood/ba-edit/edit_media.c"
symbols=()
while IFS= read -r symbol; do symbols+=("$symbol"); done < <(
  sed -n '/^static int ed_load_symbols(/,/^}/s/^[[:space:]]*ED_SYM([a-z_0-9]*, "\(av[a-z_0-9]*\)");.*/\1/p' "$media"
)
[[ ${#symbols[@]} -gt 0 ]] || { echo "missing codec API" >&2; exit 1; }
os=$(uname -s)
archives=(openjp2 avformat avcodec avutil swscale swresample mp3lame opus theora theoradec theoraenc vorbis vorbisenc vorbisfile ogg vpx x264 x265 aom)
libs=()
for lib in "${archives[@]}"; do
  path="$root/lib/lib$lib.a"
  if [[ $lib == openjp2 ]]; then path="$root/../openjpeg/lib/libopenjp2.a"; fi
  if [[ $os == Linux && ( $lib == x26[45] || $lib == openjp2 ) ]]; then
    # The RHEL SDK uses glibc's old, private *_finite names. Resolve the
    # standard math functions without linking Blender's libc compatibility TU.
    for f in atan2 exp2f exp2 exp log10 log2f log2 log powf pow; do
      echo "__${f}_finite $f"
    done >"$tmp/math"
    objcopy --redefine-syms="$tmp/math" "$path" "$tmp/$lib.a"
    path="$tmp/$lib.a"
  fi
  libs+=("$path")
done
case $os in
  Linux)
    printf '{ global:\n' >"$tmp/api"
    printf '%s;\n' "${symbols[@]}" >>"$tmp/api"
    printf 'local: *; };\n' >>"$tmp/api"
    flags=()
    for sym in "${symbols[@]}"; do flags+=("-Wl,--require-defined=$sym"); done
    name=libba_media.so
    "${CC:-cc}" -shared -o "$tmp/$name" -Wl,-z,defs,-Bsymbolic -Wl,--version-script="$tmp/api" \
      "${flags[@]}" -Wl,--start-group "${libs[@]}" -Wl,--end-group \
      "$root/../zlib/lib/libz_pic.a" -lstdc++ -lm -lpthread -ldl
    ;;
  Darwin)
    printf '_%s\n' "${symbols[@]}" >"$tmp/api"
    name=libba_media.dylib
    flags=()
    for sym in "${symbols[@]}"; do flags+=("-Wl,-u,_$sym"); done
    "${CC:-cc}" -dynamiclib -o "$tmp/$name" -Wl,-install_name,@rpath/$name \
      "${flags[@]}" -Wl,-exported_symbols_list,"$tmp/api" \
      "${libs[@]}" -lz -liconv -lc++ -framework CoreFoundation -framework VideoToolbox -framework CoreMedia \
      -framework CoreVideo -framework AudioToolbox -framework Security
    ;;
  *) echo "Unsupported host" >&2; exit 1 ;;
esac
mv "$tmp/$name" "$out/$name"
