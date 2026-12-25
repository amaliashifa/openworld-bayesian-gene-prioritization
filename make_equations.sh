#!/usr/bin/env bash
# Render the 17 displayed equations to cropped PNG images at 600 dpi.
# Requires: pdflatex (amsmath, preview, mathptmx) and pdftoppm (Poppler).
set -e
mkdir -p eqpng
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=eqpng eqs.tex >/dev/null
cd eqpng
pdftoppm -png -r 600 eqs.pdf eq
python3 - <<'PY'
from PIL import Image, ImageChops
import glob
for f in sorted(glob.glob('eq-*.png')):
    im = Image.open(f).convert('RGB')
    bb = ImageChops.difference(im, Image.new('RGB', im.size, (255, 255, 255))).getbbox()
    im.crop((max(0, bb[0]-6), max(0, bb[1]-6),
             min(im.size[0], bb[2]+6), min(im.size[1], bb[3]+6))).save(f.replace('eq-', 'c-'))
    print('wrote', f.replace('eq-', 'c-'))
PY
