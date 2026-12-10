#!/bin/bash
# Rebuild the diagrams (Graphviz) and the PDF (headless Chrome) from architecture_and_pipelines.html.
set -e
cd "$(dirname "$0")"
for f in diagrams/*.dot; do
  python3 -c "import sys; sys.stdout.write(open('$f').read().replace('#include', open('diagrams/common.inc').read()))" \
    | dot -Tsvg -o "${f%.dot}.svg"
done
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --run-all-compositor-stages-before-draw \
  --print-to-pdf="$PWD/../Team9_Architecture_and_Pipelines.pdf" "file://$PWD/architecture_and_pipelines.html"
echo "wrote docs/Team9_Architecture_and_Pipelines.pdf"
