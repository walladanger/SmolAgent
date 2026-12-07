"""Regenerate the prototype's real-manual page images (not committed: they are VW manual pages).

Usage:  python docs/prototype/make_pages.py path/to/Brake_System.pdf
Writes docs/prototype/pages/brake-p34.jpg, -p39, -p40, -p41 (200 dpi, greyscale, light sharpen),
the exact files the prototype's brake-pad answer expects. PDF page = manual page + 4.
"""
import sys
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image, ImageFilter

out = Path(__file__).parent / "pages"
out.mkdir(exist_ok=True)
doc = fitz.open(sys.argv[1])
for manual_page in (34, 39, 40, 41):
    pix = doc[manual_page + 4 - 1].get_pixmap(dpi=200)
    im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("L")
    im = im.filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2))
    im.save(out / f"brake-p{manual_page}.jpg", quality=85, optimize=True)
    print("wrote", out / f"brake-p{manual_page}.jpg")
