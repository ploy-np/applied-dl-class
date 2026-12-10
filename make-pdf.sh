#!/bin/bash
# Rebuild the downloadable PDF(s) from the HTML slides with headless Chrome.
# Usage:  ./make-pdf.sh                          (all chNN-*.html chapters)
#         ./make-pdf.sh ch01-digital-transformation
set -e
cd "$(dirname "$0")"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"

if [ $# -eq 0 ]; then
  set -- $(ls ch[0-9]*.html 2>/dev/null | sed 's/\.html$//')
fi

mkdir -p pdf
for name in "$@"; do
  echo "→ pdf/$name.pdf"
  "$CHROME" --headless=new --disable-gpu --no-pdf-header-footer \
    --run-all-compositor-stages-before-draw --virtual-time-budget=10000 \
    --print-to-pdf="$PWD/pdf/$name.pdf" "file://$PWD/$name.html" 2>/dev/null
done
