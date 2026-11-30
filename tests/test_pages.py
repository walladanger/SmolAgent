"""Stage 2: page renders, figure boxes, legends and the /api/page endpoints."""
import io
import shutil

import pymupdf as fitz
import pytest
import requests
from PIL import Image

import app


def _png(w, h, shade=200):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (shade, shade, shade)).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def legend_pdf(tmp_path):
    """A page shaped like a VW overview: legend column on the left, one figure, a small logo."""
    doc = fitz.open()
    p = doc.new_page(width=595.28, height=841.89)
    p.insert_image(fitz.Rect(43, 35, 77, 69), stream=_png(84, 84))  # logo: too small to be a figure
    p.insert_image(fitz.Rect(183, 83, 523, 489), stream=_png(500, 596))  # the figure
    y = 90
    for text in ["1 - Cover Plate", "2 - TORX® Bolt", "❑ 12 Nm", "3 - Brake Disc", "❑ Internally vented, 312",
                 "  mm diameter", "❑ Thickness: 25 mm", "10 - Guide Pins", "❑ 30 Nm"]:
        if text.startswith("❑"):  # like the VW PDFs: the box glyph and the note are separate text lines
            p.insert_text((55, y), "q", fontsize=9, fontname="zadb")  # ZapfDingbats box
            p.insert_text((71, y), text[2:], fontsize=9)
        elif text.startswith("  "):
            p.insert_text((71, y), text.strip(), fontsize=9)
        else:
            p.insert_text((43, y), text, fontsize=9)
        y += 14
    p.insert_text((60, 700), "Remove the brake caliper.", fontsize=10)  # body text: not a legend item
    path = tmp_path / "overview.pdf"
    doc.save(path)
    return path


def test_figure_boxes_skip_small_images(legend_pdf):
    with fitz.open(legend_pdf) as doc:
        figs = app.figure_boxes(doc[0], ocr=lambda png: ["N46-10100"])
    assert len(figs) == 1
    f = figs[0]
    assert [round(v) for v in (f.x, f.y, f.w)] == [183, 83, 340] and abs(f.h - 406) < 1.5
    assert f.code == "N46-10100"


def test_figure_code_absent_without_ocr(legend_pdf):
    with fitz.open(legend_pdf) as doc:
        assert app.figure_boxes(doc[0])[0].code == ""


def test_overlapping_images_merge(tmp_path):
    doc = fitz.open()
    p = doc.new_page()
    p.insert_image(fitz.Rect(100, 100, 300, 300), stream=_png(200, 200))
    p.insert_image(fitz.Rect(250, 250, 400, 400), stream=_png(150, 150))
    figs = app.figure_boxes(p)
    assert len(figs) == 1 and (round(figs[0].w), round(figs[0].h)) == (300, 300)


def test_parse_legend(legend_pdf):
    with fitz.open(legend_pdf) as doc:
        figs = app.figure_boxes(doc[0])
        items = app.parse_legend(doc[0], figs)
    names = [(i.n, i.name) for i in items]
    assert names == [(1, "Cover Plate"), (2, "TORX® Bolt"), (3, "Brake Disc"), (10, "Guide Pins")]
    assert items[1].torque_nm == 12.0 and items[3].torque_nm == 30.0
    assert items[0].torque_nm is None
    assert "Internally vented, 312 mm diameter" in items[2].notes[0]


def test_page_meta_units_and_cache(tmp_home, legend_pdf):
    class Lib:
        def pdf_path(self, f):
            return legend_pdf

    calls = []
    meta = app.page_meta(Lib(), "overview.pdf", 1, ocr=lambda png: calls.append(1) or ["A46-0087"])
    assert (meta["w"], meta["h"]) == (909, 1286)  # A4 in 110-dpi units
    assert meta["figures"][0]["code"] == "A46-0087"
    assert meta["figures"][0]["x"] == round(183 * 110 / 72)
    assert [i["name"] for i in meta["legend"]][:2] == ["Cover Plate", "TORX® Bolt"]
    again = app.page_meta(Lib(), "overview.pdf", 1, ocr=lambda png: calls.append(1) or [])
    assert again == meta and len(calls) == 1  # cached


def test_render_page_jpeg(tmp_home, legend_pdf):
    class Lib:
        def pdf_path(self, f):
            return legend_pdf

    path = app.render_page_jpeg(Lib(), "overview.pdf", 1, dpi=100)
    im = Image.open(path)
    assert im.format == "JPEG" and im.mode == "L" and abs(im.size[0] - 827) <= 1 and abs(im.size[1] - 1169) <= 1
    assert app.render_page_jpeg(Lib(), "overview.pdf", 1, dpi=100) == path


@pytest.fixture
def page_server(tmp_path, monkeypatch, embedder, legend_pdf):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path / "home"))
    folder = tmp_path / "pdfs"
    folder.mkdir()
    shutil.copy(legend_pdf, folder / "Brake System.pdf")
    core = app.Core(home=tmp_path / "home")
    core.library = app.Library(tmp_path / "home", embedder)
    core.library.index_folder(folder)
    srv = app.Server(core, app.ui_dir())
    base = srv.start().split("/?")[0]
    yield srv, base
    srv.stop()
    core.library.close()


def test_page_endpoints(page_server):
    srv, base = page_server
    h = {app.TOKEN_HEADER: srv.token}
    r = requests.get(base + "/api/page/Brake%20System.pdf/1?dpi=90", headers=h, timeout=30)
    assert r.status_code == 200 and r.headers["Content-Type"] == "image/jpeg"
    etag = r.headers["ETag"]
    r2 = requests.get(base + "/api/page/Brake%20System.pdf/1?dpi=90", headers={**h, "If-None-Match": etag}, timeout=10)
    assert r2.status_code == 304
    meta = requests.get(base + "/api/page/Brake%20System.pdf/1/meta", headers=h, timeout=60).json()
    assert len(meta["figures"]) == 1 and meta["legend"][0]["name"] == "Cover Plate"
    assert requests.get(base + "/api/page/Brake%20System.pdf/1/meta", timeout=5).status_code == 403


@pytest.mark.parametrize("path", ["/api/page/Brake%20System.pdf/2", "/api/page/nope.pdf/1",
                                  "/api/page/Brake%20System.pdf/0", "/api/page/Brake%20System.pdf/x",
                                  "/api/page/..%2Fapp.py/1"])
def test_page_endpoint_rejects(page_server, path):
    srv, base = page_server
    assert requests.get(base + path, headers={app.TOKEN_HEADER: srv.token}, timeout=10).status_code == 404


def test_window_endpoint_and_manuals(page_server):
    srv, base = page_server
    h = {app.TOKEN_HEADER: srv.token}
    st = requests.get(base + "/api/state", headers=h, timeout=10).json()
    assert st["manuals"] == {"Brake System.pdf": 1}
    r = requests.post(base + "/api/window", json={"file": "Brake System.pdf", "page": 1}, headers=h, timeout=5).json()
    assert r["opened"] is False and "/api/page/Brake%20System.pdf/1" in r["url"]
    opened = []
    srv.open_window = lambda link, title: opened.append((link, title))
    assert requests.post(base + "/api/window", json={"file": "Brake System.pdf", "page": 1}, headers=h, timeout=5).json()["opened"]
    assert opened[0][1] == "Brake System p.1"
    assert requests.post(base + "/api/window", json={"file": "x.pdf", "page": 1}, headers=h, timeout=5).status_code == 404


def test_meta_has_text_lines(tmp_home, legend_pdf):
    class Lib:
        def pdf_path(self, f):
            return legend_pdf

    meta = app.page_meta(Lib(), "overview.pdf", 1, ocr=None)
    assert any(ln[0] == round(43 * 110 / 72) for ln in meta["lines"])


def test_name_score():
    assert app._name_score("guide pins", "Guide Pins") == 1.0
    assert app._name_score("the brake caliper", "Brake Caliper") == 1.0
    assert app._name_score("spring", "Brake Hose with Ring Connection and Banjo Bolt") == 0.0


def test_legend_marks_locate_item_numbers(legend_pdf):
    """Stage 7: a fake OCR digit box inside a figure locates the matching legend item number."""
    import pymupdf as fitz
    with fitz.open(legend_pdf) as doc:
        p = doc[0]
        figs = app.figure_boxes(p, ocr=lambda png: ["N46-10100"])
        legend = app.parse_legend(p, figs)
        # one digit box at (100, 200, 20, 20) in the 300-dpi crop, reading "10" (Guide Pins)
        marks = app.legend_marks(p, figs, legend, lambda png: [("10", 100.0, 200.0, 20.0, 20.0)])
    assert marks and marks[0][0][0] == 10
    # item 10 -> the figure's digit centroid mapped back into UNIT_DPI page pixels (crop is 300 dpi)
    assert abs(marks[0][0][1] - round((183 + (100 + 10) / (340 * 300 / 72) * 340) * 110 / 72)) <= 2


def test_page_meta_includes_marks(tmp_home, legend_pdf):
    class Lib:
        def pdf_path(self, f):
            return legend_pdf

    meta = app.page_meta(Lib(), "overview.pdf", 1, ocr=lambda png: ["N46-10100"],
                         ocr_boxes=lambda png: [("2", 10.0, 10.0, 8.0, 8.0)])
    assert "marks" in meta["figures"][0] and meta["figures"][0]["marks"][0][0] == 2


def test_figure_for_endpoint(page_server):
    srv, base = page_server
    h = {app.TOKEN_HEADER: srv.token}
    got = requests.get(base + "/api/figure-for", params={"file": "Brake System.pdf", "part": "guide pins", "near": 1},
                       headers=h, timeout=60).json()["found"]
    assert got["page"] == 1 and got["item"]["name"] == "Guide Pins" and got["item"]["torque_nm"] == 30.0
    none = requests.get(base + "/api/figure-for", params={"file": "Brake System.pdf", "part": "flux capacitor"},
                        headers=h, timeout=60).json()["found"]
    assert none is None
