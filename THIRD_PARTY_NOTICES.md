# Third-Party Notices

Baku is distributed under the MIT License (see `LICENSE`). This file lists
third-party components and assets included in or distributed with Baku, with
their licenses and attributions.

## DejaVu Sans 2.37

Baku's built-in font (`blood/ba-blend/embed_bfont.blood`,
`blood/ba-blend/font_bfont.blood`) embeds DejaVu Sans 2.37 outline data.
DejaVu fonts are (c) Bitstream (Bitstream Vera Fonts Copyright) with DejaVu
changes in the public domain; imported glyphs are (c) Tavmjong Bah (Arev Fonts
Copyright), and AMSfonts glyphs are (c) American Mathematical Society. The full
permissive license texts are in `blood/ba-blend/LICENSE-DejaVu.txt`.

## Blender Cycles 5.3

The standalone render worker in `native/ba-cycles-worker` and the spectral
tables in `blood/ba-core/blend_bridge/spectral.blood` (from Blender's
`intern/cycles/kernel/tables.h`) are derived from Blender/Cycles 5.3,
Copyright Blender Foundation, licensed under the Apache License, Version 2.0.
`native/ba-cycles-worker/CMakeLists.txt` also links Blender's `bf_intern_sky`
(`intern/sky/source/sky_math.h`, GPL-2.0-or-later) and, on Linux,
`bf_intern_libc_compat` (GPL-2.0-or-later) from the same Blender 5.3 SDK.

## MikkTSpace

`blood/ba-bake-gpu/mikktspace.blood` is a Blood port of MikkTSpace,
Copyright (C) 2011 Morten S. Mikkelsen, licensed under the zlib license. The
port is based on bevy_mikktspace 1.0.0, Copyright (c) 2017 The mikktspace
Library Developers, licensed under Zlib AND (MIT OR Apache-2.0).

## FFmpeg and bundled codec libraries

`tools/build-edit-codecs.sh` relinks the Blender precompiled FFmpeg 8 SDK
archives together with the codec libraries it names (`openjp2`, `avformat`,
`avcodec`, `avutil`, `swscale`, `swresample`, `mp3lame`, `opus`,
`theora`, `theoradec`, `theoraenc`, `vorbis`, `vorbisenc`, `vorbisfile`,
`ogg`, `vpx`, `x264`, `x265`, `aom`) into a separate dynamically loaded
`libba_media` shared library. FFmpeg is licensed under the GNU Lesser General
Public License, version 2.1 or later (`LGPL-2.1-or-later`); the bundled
libraries retain their respective upstream licenses. Statically linking the
GPL-2.0-or-later `x264` and `x265` encoders into `libba_media` makes the
combined `libba_media` shared library subject to GPL-2.0-or-later
redistribution terms, as described in FFmpeg 8's `LICENSE.md`.

## BLAKE3 1.8.9

The vendored BLAKE3 1.8.9 C implementation in
`native/ba-cycles-worker/vendor/blake3/` is by the BLAKE3 team and is
available under CC0-1.0, Apache-2.0, or Apache-2.0 WITH LLVM-exception, at
your option. The license texts are included in that directory as
`LICENSE_CC0`, `LICENSE_A2`, and `LICENSE_A2LLVM`.

## ufbx_write

Baku's `blood/ufbx-write` package is a pure-Blood port of ufbx_write, Copyright (c) 2026
Samuli Raivio, dual-licensed under the MIT License or the Unlicense (public
domain), at your option. The full text is in
`blood/ufbx-write/LICENSE-ufbx.txt`.

## OpenColorIO, AgX, Filmic, ACES and display-transform tables

The display-view and compositor tables in `blood/ba-imaging/view_luts_gen.blood` and
`blood/ba-edit/compositor_luts_gen.blood` follow Blender 5.3's OpenColorIO
configuration (`datafiles/colormanagement/config.ocio`). AgX by Troy Sobotka,
further developed by Zijun Eary Zhou, Mark Faderbauer and Sakari Kapanen;
Filmic by Troy Sobotka; Khronos PBR Neutral by the Khronos Group; ACES 1.3
and ACES 2.0 by the Academy Software Foundation, with ACES transforms using
the OpenColorIO built-ins. No OpenColorIO dependency is needed at runtime.

## anomalyco/blood-p2p and external Blood GPU packages

Baku's Blood packages depend on `anomalyco/blood-p2p` (MIT) and external
MIT-licensed Blood GPU packages.
