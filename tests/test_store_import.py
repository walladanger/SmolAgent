"""Import extras (v0.4 Stage 7 P1, Task 4): renders, figures, legends, specs, tables, procedures and codes are made
once at import, so the page and figure services never open a PDF at question time."""
import json
import shutil

import pymupdf as fitz
import pytest

import app
from test_pages import legend_pdf  # noqa: F401  (fixture)


def test_legend_spec_verbatim():
    li = app.LegendItem(7, "Nut", ["60 Nm", "M14 x 1.5", "Always replace if removed"], 60.0)
    text = "7 - Nut\n60 Nm\nM14 x 1.5\nAlways replace if removed"
    specs = app.extract_specs(text, [li], [])
    assert len(specs) == 1
    s = specs[0]
    assert {k: s[k] for k in ("item", "part", "value", "value_num", "unit", "checked", "method")} == {
        "item": "7", "part": "Nut", "value": "60 Nm", "value_num": 60.0, "unit": "Nm", "checked": 1,
        "method": "legend"}
    assert "M14 x 1.5" in s["notes"] and "Always replace if removed" in s["notes"]


def test_unchecked_spec_flagged():
    li = app.LegendItem(2, "Bolt", ["25 Nm"], 25.0)
    assert app.extract_specs("2 - Bolt (value printed in the figure only)", [li], [])[0]["checked"] == 0


def test_torque_angle_and_ranges_stay_verbatim():
    text = "Tightening torque: 30 Nm + 90°\nPad thickness 2 ... 14 mm\nNot a spec: M14 x 1.5"
    specs = app.extract_specs(text, [], [])
    assert [(s["value"], s["value_num"], s["unit"], s["method"]) for s in specs] == [
        ("30 Nm + 90°", 30.0, "Nm", "text"), ("2 ... 14 mm", None, "mm", "text")]
    assert specs[0]["part"] == "Tightening torque" and all(s["checked"] for s in specs)


def test_table_specs():
    rows = [["Component", "Torque"], ["Wheel bolt", "120 Nm"], ["Caliper bracket -G1-", "200 Nm + 90°"]]
    specs = app.extract_specs("Wheel bolt 120 Nm\nCaliper bracket -G1- 200 Nm + 90°", [], [rows])
    assert [(s["item"], s["value"], s["method"]) for s in specs] == [
        ("Wheel bolt", "120 Nm", "table"), ("Caliper bracket -G1-", "200 Nm + 90°", "table")]
    assert specs[1]["part_code"] == "G1"


def test_part_code_and_dtc_codes():
    got = app.extract_codes("Left Front Body Acceleration Sensor -G341- sets P0300 and needs part 5Q0 615 424 A")
    assert ("G341", "part_code") in got and ("P0300", "dtc") in got and ("5Q0615424A", "part_no") in got
    assert app.extract_codes("Torque 2014 115 125 Nm") == []  # digits only: a measurement, not a part number


def test_steps_from_dashed_lines():
    assert app.extract_steps(["– Remove bolts -1-.", "– Lift off caliper."]) == ["Remove bolts -1-.",
                                                                                 "Lift off caliper."]
    # a step broken over two lines is joined; a legend item ends it
    assert app.extract_steps(["– Unclip the brake hose from the", "bracket -2-.", "3 - Bracket", "Body text."]) == [
        "Unclip the brake hose from the bracket -2-."]
    assert app.step_refs("– Remove heat shield ⇒ page 24 and ⇒ Rep. gr. 26.") == [{"page": 24},
                                                                                {"ref": "Rep. gr. 26"}]


@pytest.fixture
def imported(tmp_path, embedder, legend_pdf):  # noqa: F811
    folder = tmp_path / "pdfs"
    folder.mkdir()
    shutil.copy(legend_pdf, folder / "overview.pdf")
    lib = app.Library(tmp_path / "home", embedder)
    lib.index_folder(folder)
    yield lib
    lib.close()


def test_import_writes_render_and_figures(imported, legend_pdf, tmp_home):  # noqa: F811
    lib, db = imported, imported._db
    sid = lib.source_id("overview.pdf")
    render_sha, meta_json = db.execute("SELECT render_sha, meta_json FROM pages WHERE source_id=? AND page=1",
                                       (sid,)).fetchone()
    assert lib.media.path(render_sha, db).exists()
    assert lib.media.path(render_sha, db).read_bytes()[:3] == b"\xff\xd8\xff"
    figs = db.execute("SELECT x, y, w, h, crop_sha FROM figures WHERE source_id=?", (sid,)).fetchall()
    assert len(figs) == 1 and lib.media.path(figs[0][4], db).read_bytes()[:4] == b"\x89PNG"
    legend = db.execute("SELECT item, part, torque_nm FROM legend_items WHERE source_id=? ORDER BY id",
                        (sid,)).fetchall()
    assert legend == [("1", "Cover Plate", None), ("2", "TORX® Bolt", 12.0), ("3", "Brake Disc", None),
                      ("10", "Guide Pins", 30.0)]

    class Pdf:  # the v0.3 page service, straight from the PDF
        def pdf_path(self, f):
            return legend_pdf

    want = app.page_meta(Pdf(), "overview.pdf", 1, ocr=app.ocr_png)
    assert json.loads(meta_json) == want
    with fitz.open(legend_pdf) as doc:
        assert round(figs[0][0]) == round(app.figure_boxes(doc[0])[0].x)


def test_import_writes_specs(imported):
    rows = imported._db.execute("SELECT item, part, value, unit, method, checked FROM specs ORDER BY id").fetchall()
    assert ("2", "TORX® Bolt", "12 Nm", "Nm", "legend", 1) in rows
    assert ("10", "Guide Pins", "30 Nm", "Nm", "legend", 1) in rows
    assert ("3", "Brake Disc", "25 mm", "mm", "legend", 1) in rows


def test_import_writes_procedures_and_steps(tmp_path, embedder):
    folder = tmp_path / "pdfs"
    folder.mkdir()
    doc = fitz.open()
    # ASCII dashes: the PDF's base-14 font can't draw an en dash (real VW manuals use "–", see the test above)
    for body in ["Removing\n- Remove bolts -1-.\n- Lift off caliper, see page 2.", "Installing\n- Fit caliper.\n"
                 "- Tighten bolts to 35 Nm."]:
        p = doc.new_page()
        p.insert_textbox(fitz.Rect(72, 72, 520, 400), body, fontsize=11)
    doc.set_toc([[1, "Brake caliper", 1]])
    doc.save(folder / "caliper.pdf")
    doc.close()
    lib = app.Library(tmp_path / "home", embedder)
    lib.index_folder(folder)
    procs = lib._db.execute("SELECT id, title, page_from, page_to FROM procedures").fetchall()
    assert [p[1:] for p in procs] == [("Brake caliper", 1, 2)]
    steps = lib._db.execute("SELECT idx, text, page, refs_json FROM steps ORDER BY idx").fetchall()
    assert [s[:3] for s in steps] == [(1, "Remove bolts -1-.", 1), (2, "Lift off caliper, see page 2.", 1),
                                      (3, "Fit caliper.", 2), (4, "Tighten bolts to 35 Nm.", 2)]
    assert json.loads(steps[1][3])[0] == {"page": 2}
    assert lib._db.execute("SELECT value, method FROM specs").fetchall() == [("35 Nm", "text")]
    lib.close()


def test_reimport_replaces_extras(imported, tmp_path):
    lib = imported
    before = {t: lib._db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("figures", "legend_items", "specs", "pages")}
    src = lib.pdf_path("overview.pdf")
    src.write_bytes(src.read_bytes() + b"\n%changed\n")
    assert lib.index_folder(src.parent).updated == ["overview.pdf"]
    after = {t: lib._db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in before}
    assert after == before
