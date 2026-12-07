"""Stage 7: where the orange ring goes (arrows, legend leader lines, vision model, figure fallback)."""
import io
import json

import numpy as np
import pymupdf as fitz
import pytest
import requests
from PIL import Image, ImageDraw

import app
from test_pages import legend_pdf, page_server  # noqa: F401  (fixtures)


def _drawing(arrows=((300, 200), (300, 420))) -> np.ndarray:
    """A white 600x600 'figure': thin lines everywhere plus solid black arrowheads at `arrows`."""
    im = Image.new("L", (600, 600), 255)
    d = ImageDraw.Draw(im)
    for i in range(-600, 600, 40):  # parallel hatching: thin lines never survive the erosion
        d.line([(i, 0), (i + 600, 600)], fill=0, width=2)
    for x, y in arrows:
        d.polygon([(x, y), (x + 40, y + 20), (x, y + 40)], fill=0)
    return np.array(im)


def test_find_arrows_keeps_solid_heads_not_lines():
    got = app.find_arrows(_drawing())
    assert len(got) == 2
    centres = sorted(((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1 in got)
    assert abs(centres[0][1] - 220) < 15 and abs(centres[1][1] - 440) < 15
    assert app.find_arrows(_drawing(arrows=())) == []


def test_follow_leader_walks_a_bent_line_to_the_part():
    im = Image.new("L", (400, 400), 255)
    d = ImageDraw.Draw(im)
    d.text((100, 20), "9", fill=0)
    d.line([(103, 50), (103, 150)], fill=0, width=2)      # straight down…
    d.line([(103, 150), (180, 260)], fill=0, width=2)     # …then a bend towards the part
    d.rectangle([(170, 255), (320, 380)], outline=0, width=2)  # the part's outline
    end = app.follow_leader(np.array(im), (98, 18, 110, 34))
    assert end is not None
    x, y, dx, dy = end
    assert 160 <= x <= 200 and 240 <= y <= 275 and dy > 0


def test_follow_leader_ignores_neighbouring_numbers():
    im = Image.new("L", (300, 300), 255)
    d = ImageDraw.Draw(im)
    d.rectangle([(130, 20), (145, 40)], fill=0)  # a neighbouring "10", blanked by `others`
    assert app.follow_leader(np.array(im), (100, 20, 112, 40), [(130, 20, 145, 40)]) is None


@pytest.fixture
def lib(legend_pdf, tmp_home):  # noqa: F811
    class Lib:
        def pdf_path(self, f):
            return legend_pdf

    return Lib()


def test_locate_falls_back_to_the_figure(lib):
    got = app.locate_part(lib, "overview.pdf", 1, "flux capacitor", "", ocr_boxes_fn=None)
    k = 110 / 72
    assert got["how"] == "figure" and got["figure"] == 0 and got["item"] is None
    x, y, w, h = got["box"]
    assert abs(x - (183 + 340 * 0.08) * k) < 3 and abs(w - 340 * 0.84 * k) < 3


def test_locate_uses_the_legend_number(lib):
    seen = []

    def fake_ocr(png):
        seen.append(Image.open(io.BytesIO(png)).size)
        return [("3", 100, 100, 120, 130), ("10", 400, 600, 440, 630)]

    got = app.locate_part(lib, "overview.pdf", 1, "guide pins", "", ocr_boxes_fn=fake_ocr)
    assert got["item"] == 10 and got["how"] in ("label", "leader") and seen
    s = 300 / 72  # crop pixels per point; the box is centred on the "10" label (no line leaves it here)
    cx = (got["box"][0] + got["box"][2] / 2) * 72 / 110
    assert abs(cx - (183 + 420 / s)) < 4


def test_locate_prefers_a_valid_vision_box_and_caches(lib):
    calls = []

    def vision(png, part):
        calls.append(part)
        return [100, 200, 300, 150]

    a = app.locate_part(lib, "overview.pdf", 1, "brake disc", "", ocr_boxes_fn=None, vision=vision)
    b = app.locate_part(lib, "overview.pdf", 1, "brake disc", "", ocr_boxes_fn=None, vision=vision)
    assert a == b and a["how"] == "vision" and calls == ["brake disc"]
    bad = app.locate_part(lib, "overview.pdf", 1, "cover plate", "", ocr_boxes_fn=None, vision=lambda p, q: [5000, 1, 2, 3])
    assert bad["how"] == "figure"


def test_vision_box_reads_fractions_and_thousandths():
    png = io.BytesIO()
    Image.new("L", (400, 200), 255).save(png, "PNG")

    class R:
        def __init__(self, body):
            self.body = body

        def raise_for_status(self):
            pass

        def json(self):
            return {"response": json.dumps(self.body)}

    sent = []

    def post(url, json=None, timeout=None):
        sent.append(json)
        return R(answers.pop(0))

    answers = [{"x": 0.5, "y": 0.5, "w": 0.25, "h": 0.1}, {"x": 500, "y": 500, "w": 250, "h": 100}, {"found": False}]
    assert app.vision_box("http://e", "m", png.getvalue(), "pin", post=post) == [200, 100, 100, 20]
    assert app.vision_box("http://e", "m", png.getvalue(), "pin", post=post) == [200, 100, 100, 20]
    assert app.vision_box("http://e", "m", png.getvalue(), "pin", post=post) is None
    assert sent[0]["images"] and sent[0]["format"] == "json" and "pin" in sent[0]["prompt"]


def test_locate_endpoint(page_server):  # noqa: F811
    srv, base = page_server
    h = {app.TOKEN_HEADER: srv.token}
    got = requests.get(base + "/api/locate", params={"file": "Brake System.pdf", "page": 1, "part": "nothing here"},
                       headers=h, timeout=60).json()["found"]
    assert got["how"] == "figure" and len(got["box"]) == 4
    assert requests.get(base + "/api/locate", params={"file": "x.pdf", "page": 1}, headers=h, timeout=10).status_code == 404
    assert requests.get(base + "/api/locate", params={"file": "Brake System.pdf", "page": 1}, timeout=10).status_code == 403
