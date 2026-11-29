"""Regenerate packaging/icon.ico (wrench glyph): python packaging/make_icon.py"""
from pathlib import Path

from PIL import Image, ImageDraw

S = 1024
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle((40, 40, S - 40, S - 40), radius=220, fill=(31, 41, 55, 255))
# wrench: diagonal handle + open-jaw head
d.line((300, 724, 640, 384), fill=(243, 244, 246, 255), width=130)
d.ellipse((560, 170, 860, 470), fill=(243, 244, 246, 255))
d.polygon([(700, 320), (880, 140), (940, 200), (760, 380)], fill=(31, 41, 55, 255))
d.ellipse((220, 640, 380, 800), fill=(243, 244, 246, 255))
d.ellipse((265, 685, 335, 755), fill=(31, 41, 55, 255))
img.save(Path(__file__).with_name("icon.ico"), sizes=[(256, 256), (48, 48), (32, 32), (16, 16)])
