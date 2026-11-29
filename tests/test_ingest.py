import io

import pymupdf as fitz
import pytest
from PIL import Image, ImageDraw, ImageFont

from app import (IngestError, Page, chunk_page, data_dir, extract_pages,
                 load_settings, save_settings)


def test_text_page_extracted(text_pdf):
    pages = list(extract_pages(text_pdf, "brakes.pdf"))
    assert pages[0].page == 1 and "caliper guide bolts" in pages[0].text


def test_ocr_reads_diagram_label(diagram_pdf):
    p = [pg for pg in extract_pages(diagram_pdf, "wiring.pdf") if pg.has_images][0]
    up = p.diagram_text.upper().replace(" ", "")
    assert "RELAY167" in up and "SB12" in up


def test_diagram_text_drops_lines_already_in_text_layer(tmp_path):
    img = Image.new("RGB", (600, 200), "white")
    ImageDraw.Draw(img).text((20, 60), "RELAY 167", fill="black",
                             font=ImageFont.load_default(size=48))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 60), "RELAY 167 is the main relay for the fuel pump circuit.")
    page.insert_image(fitz.Rect(72, 100, 522, 250), stream=buf.getvalue())  # >= 10% of the page: OCR'd
    path = tmp_path / "both.pdf"
    doc.save(path)
    page = list(extract_pages(path, "both.pdf"))[0]
    assert "RELAY 167" in page.text
    assert "RELAY" not in page.diagram_text.upper()


def test_chunks_stay_on_page_with_overlap():
    cs = chunk_page(Page("a.pdf", 7, "x" * 2500, "", False))
    assert [c.page for c in cs] == [7, 7, 7] and all(len(c.text) <= 1000 for c in cs)
    assert cs[0].text[-150:] == cs[1].text[:150]


def test_diagram_text_becomes_diagram_chunk():
    assert chunk_page(Page("w.pdf", 2, "", "RELAY 167\nFUSE SB12", True))[0].kind == "diagram"


def test_corrupt_pdf_raises_ingest_error(corrupt_pdf):
    with pytest.raises(IngestError):
        list(extract_pages(corrupt_pdf, "bad.pdf"))


def test_settings_roundtrip_and_corrupt_file(tmp_home):
    s = load_settings(); s.engine_model = "x"; save_settings(s)
    assert load_settings().engine_model == "x"
    (data_dir() / "config.json").write_text("{not json")
    assert load_settings().engine_port == 11435 and load_settings().provider == "engine"


# ---- final fix wave: R12 (OCR only when images cover >= 10% of the page, or text < 50 chars) ----
LONG_TEXT = "Remove the two caliper guide bolts, then lift the caliper off the rotor."


def _pdf_with_image(tmp_path, rect, text):
    img = Image.new("RGB", (300, 300), "white")
    ImageDraw.Draw(img).text((20, 120), "LOGO", fill="black", font=ImageFont.load_default(size=48))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    doc = fitz.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 60), text)
    page.insert_image(rect, stream=buf.getvalue())
    path = tmp_path / "p.pdf"
    doc.save(path)
    return path


def _ocr_calls(path):
    calls = []
    pages = list(extract_pages(path, "p.pdf", ocr=lambda png: calls.append(png) or ["X"]))
    return len(calls), pages[0]


def test_small_logo_with_text_is_not_ocrd(tmp_path):
    n, page = _ocr_calls(_pdf_with_image(tmp_path, fitz.Rect(500, 20, 560, 80), LONG_TEXT))  # ~0.7% of the page
    assert n == 0 and page.has_images and page.diagram_text == ""


def test_large_diagram_is_ocrd(tmp_path):
    n, page = _ocr_calls(_pdf_with_image(tmp_path, fitz.Rect(72, 100, 372, 400), LONG_TEXT))  # ~18%
    assert n == 1 and page.diagram_text == "X"


def test_image_cover_is_clipped_to_the_page(tmp_path):
    # a big image that is almost entirely off the page counts only for its visible part
    n, _ = _ocr_calls(_pdf_with_image(tmp_path, fitz.Rect(560, 800, 1160, 1400), LONG_TEXT))
    assert n == 0


def test_little_text_is_ocrd_even_with_a_tiny_image(tmp_path):
    n, _ = _ocr_calls(_pdf_with_image(tmp_path, fitz.Rect(500, 20, 560, 80), "Fig. 3"))
    assert n == 1
