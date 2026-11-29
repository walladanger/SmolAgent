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
    page.insert_image(fitz.Rect(72, 100, 372, 200), stream=buf.getvalue())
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
