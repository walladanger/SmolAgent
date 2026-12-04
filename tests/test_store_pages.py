"""Page and figure services read the store (v0.4 Stage 7 P1, Task 5): after import, no manual PDF is opened to
answer, show a page, show a figure, place markup or describe a point."""
import shutil

import pytest
import pymupdf

import app
from conftest import CITES_P1_P2, ScriptedModel
from test_pages import legend_pdf  # noqa: F401  (fixture)


@pytest.fixture
def store_home(tmp_path, monkeypatch, embedder, legend_pdf, _sample_pdf):  # noqa: F811
    home = tmp_path / "home"
    monkeypatch.setenv("SMOLAGENT_HOME", str(home))
    folder = tmp_path / "pdfs"
    folder.mkdir()
    shutil.copy(legend_pdf, folder / "overview.pdf")
    shutil.copy(_sample_pdf, folder / "sample.pdf")
    lib = app.Library(home, embedder)
    lib.index_folder(folder)
    lib.close()
    return home


def _no_pdf(monkeypatch):
    def refuse(*a, **kw):
        raise AssertionError("a PDF was opened at question time")

    monkeypatch.setattr(pymupdf, "open", refuse)
    monkeypatch.setattr(pymupdf, "Document", refuse)


def test_no_pdf_opened_after_import(store_home, embedder, monkeypatch):
    lib = app.Library(store_home, embedder)
    _no_pdf(monkeypatch)
    jpg = app.render_page_jpeg(lib, "overview.pdf", 1)
    assert jpg.read_bytes()[:3] == b"\xff\xd8\xff"
    small = app.render_page_jpeg(lib, "overview.pdf", 1, dpi=100)
    from PIL import Image

    im = Image.open(small)
    assert im.mode == "L" and abs(im.size[0] - 827) <= 2
    assert app.render_page(lib, "sample.pdf", 2).read_bytes()[:4] == b"\x89PNG"
    meta = app.page_meta(lib, "overview.pdf", 1)
    assert len(meta["figures"]) == 1 and meta["legend"][0]["name"] == "Cover Plate"
    got = app.find_figure(lib, "overview.pdf", "guide pins", near=1)
    assert got and got["page"] == 1 and got["item"]["name"] == "Guide Pins"
    loc = app.locate_part(lib, "overview.pdf", 1, part="Guide Pins", ocr_boxes_fn=None,
                          vision=lambda png, part: [10, 10, 50, 50])
    assert loc["how"] == "vision" and loc["figure"] == 0
    s = 300 / 72
    k = 110 / 72
    lx, ly = 183 + 420 / s, 83 + 615 / s
    spot = app.describe_point(lib, "overview.pdf", 1, lx * k, ly * k,
                              ocr_boxes_fn=lambda png: [("10", 400, 600, 440, 630)])
    assert "nearest legend item 10 Guide Pins" in spot
    lib.close()


def test_core_answers_without_opening_a_pdf(store_home, monkeypatch):
    core = app.Core(home=store_home, model=ScriptedModel(answer=CITES_P1_P2))
    _no_pdf(monkeypatch)
    evs = list(core.ask("caliper?", core.new_session()))
    assert evs[-1].kind == "answer"
    assert [(f, p) for f, p, _ in evs[-1].pages] == [("sample.pdf", 2), ("sample.pdf", 1)]
    figs = core._candidate_figures("brake disc guide pins")
    assert figs and figs[0][0] == "overview.pdf" and figs[0][3].size[0] > 10
    core.library.close()


def test_store_crop_matches_pdf_crop(store_home, embedder, legend_pdf):  # noqa: F811
    lib = app.Library(store_home, embedder)
    with app._PageSource(lib, "overview.pdf", 1) as src:
        assert src.rec is not None
        gray, png, s = src.crop(0, src.figures()[0])
    with pymupdf.open(legend_pdf) as doc:
        want, _png, s2 = app._figure_crop(doc[0], app.figure_boxes(doc[0])[0])
    assert gray.shape == want.shape and s == s2 and (gray == want).all()
    lib.close()


def test_missing_pdf_still_works(store_home, embedder, tmp_path):
    shutil.rmtree(tmp_path / "pdfs")  # the PDFs are only needed for Open original and re-import
    lib = app.Library(store_home, embedder)
    assert app.page_meta(lib, "overview.pdf", 1)["legend"]
    assert app.render_page_jpeg(lib, "sample.pdf", 1).exists()
    assert lib.search("caliper guide bolts")[0].page == 1
    lib.close()


def test_page_endpoint_serves_the_stored_render(store_home, embedder):
    import requests

    core = app.Core(home=store_home)
    srv = app.Server(core, app.ui_dir())
    base = srv.start().split("/?")[0]
    try:
        h = {app.TOKEN_HEADER: srv.token}
        r = requests.get(base + "/api/page/overview.pdf/1?dpi=200", headers=h, timeout=30)
        assert r.status_code == 200 and r.content[:3] == b"\xff\xd8\xff"
        sha = core.library.page_record("overview.pdf", 1)["render_sha"]
        assert r.headers["ETag"] == f'"{sha}"'
    finally:
        srv.stop()
        core.library.close()
