#!/bin/sh
# fonts/build.sh: the page's two fonts as WOFF2 subsets. Both are under the SIL Open Font License (OFL-*.txt beside them).
#   Space Grotesk: the variable font, its weight axis cut to 400-500 (Regular for the description, Medium for the tagline), Basic Latin and the few
#   signs the page uses; no ligature feature. JetBrains Mono Regular: ASCII; NO `calt`, no ligatures in the file at all (the install line).
# Needs fonttools and brotli (pip install fonttools brotli). SRC: a folder with SpaceGrotesk-VF.ttf, JetBrainsMono-Regular.ttf and their OFL-*.txt.
#   SRC=/path/to/fonts fonts/build.sh
set -e
SRC=$(cd "${SRC:?set SRC to the folder with the source fonts}" && pwd); PY=${PY:-python3}; cd "$(dirname "$0")"
$PY - "$SRC" <<'EOF'
import sys
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
from fontTools import subset
src = sys.argv[1]
def sub(font, out, unicodes, features):
    o = subset.Options(); o.flavor = 'woff2'; o.layout_features = features; o.hinting = False; o.desubroutinize = True; o.name_IDs = [1, 2, 3, 4, 6, 13, 14]; o.notdef_outline = True
    s = subset.Subsetter(o); s.populate(unicodes=unicodes); s.subset(font); font.flavor = 'woff2'; font.save(out)
latin = list(range(0x20, 0x7f))
f = TTFont(src + '/SpaceGrotesk-VF.ttf'); f = instancer.instantiateVariableFont(f, {'wght': (400, 500)})
sub(f, 'SpaceGrotesk-400-500.woff2', latin + [0xa0, 0xa9, 0xb7, 0x2013, 0x2014, 0x2019, 0x2193], ['kern', 'mark', 'mkmk', 'ccmp', 'locl'])
sub(TTFont(src + '/JetBrainsMono-Regular.ttf'), 'JetBrainsMono-Regular.woff2', latin, ['ccmp', 'locl'])
EOF
cp "$SRC/OFL-SpaceGrotesk.txt" "$SRC/OFL-JetBrainsMono.txt" .
ls -la *.woff2