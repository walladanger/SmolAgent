"""Catalogue v2, part 1 (catalogue rules): what every page and figure is, where it is on the car, and a picture
picker that never shows a figure from another area of the car."""
import sqlite3
from pathlib import Path

import pymupdf as fitz
import pytest

import app
from test_pages import _png, legend_pdf  # noqa: F401  (fixture)

FIXTURES = Path(__file__).parent / "fixtures"


# ---- Task 1: store schema v2 ----
def test_new_store_is_schema_2(tmp_path):
    conn = app.open_store(tmp_path / "c.db")
    assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "2"
    cols = {r[1] for r in conn.execute("PRAGMA table_info(figures)")}
    assert {"section_id", "procedure_id", "system", "zone", "side", "view", "description", "svg_sha"} <= cols
    pcols = {r[1] for r in conn.execute("PRAGMA table_info(pages)")}
    assert {"rep_gr", "system", "zone", "side", "kinds_json", "summary", "clean_json", "clean_text", "svg_sha",
            "cat_by", "cat_state"} <= pcols
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"systems", "parts", "part_mentions", "catalogue_flags"} <= names
    assert conn.execute("SELECT name, default_zone FROM systems WHERE rep_gr=19").fetchone() == (
        "Cooling system", "engine_bay")
    assert conn.execute("SELECT default_zone FROM systems WHERE rep_gr=55").fetchone() == (None,)
    conn.close()


def test_v1_store_migrates_and_keeps_rows(tmp_path):
    path = tmp_path / "v1.db"
    raw = sqlite3.connect(path)
    raw.executescript((FIXTURES / "store_v1.sql").read_text())
    raw.execute("INSERT INTO meta VALUES('schema_version','1')")
    raw.execute("INSERT INTO sources(id, kind, key) VALUES(1,'manual','a.pdf')")
    raw.executemany("INSERT INTO pages(source_id, page, text, diagram_text, has_images) VALUES(1,?,?,'',0)",
                    [(i, f"page {i}") for i in (1, 2, 3)])
    raw.commit()
    raw.close()
    conn = app.open_store(path)
    assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "2"
    assert conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0] == 3
    assert "zone" in {r[1] for r in conn.execute("PRAGMA table_info(pages)")}
    conn.close()
    conn = app.open_store(path)  # reopening a migrated store is a no-op
    assert conn.execute("SELECT COUNT(*) FROM systems").fetchone()[0] == len(app.SYSTEM_SEED)
    conn.close()


# ---- Task 2: repair group, system, zone ----
def test_repair_group_variants():
    assert app.repair_group("Passat CC 2009 ➤\nCooling system - Edition 05.2013\n19 – Cooling system\nRep. gr. 19") == 19
    assert app.repair_group("Rep. Gr.55 Bonnet, lids") == 55
    assert app.repair_group("RG 47 Brakes") == 47
    assert app.repair_group("Index") is None
    assert app.repair_group("Remove heat shield ⇒ Rep. gr. 26.") is None  # a cross-reference, not this page's group


def test_zone_from_titles_beats_group_default():
    assert app.zone_for(["Rear lid", "Removing and installing rear lid lock"], None) == ("rear", None)
    assert app.zone_for(["Bonnet", "Bonnet lock"], None) == ("front", None)
    assert app.zone_for(["Lock carrier", "Service position"], "front") == ("front", None)
    assert app.zone_for(["Radiator"], "engine_bay") == ("engine_bay", None)
    assert app.zone_for(["Front left wheel housing liner"], None) == ("wheel", "left")
    assert app.zone_for(["Something"], None) == (None, None)
    assert app.zone_for(["Something"], "cabin") == ("cabin", None)


# ---- Task 3: noise lines and clean text ----
def test_running_header_and_page_number_are_noise():
    pages = {i: [[43, 20, 300, 30, "Passat CC 2009 ➤"], [500, 800, 540, 810, f"Page {i}"],
                 [43, 100, 300, 110, f"– Remove bolt -{i}-."]] for i in range(1, 11)}
    noise = app.noise_keys(pages)
    got = app.clean_lines(pages[3], noise)
    assert [ln[4] for ln in got] == ["– Remove bolt -3-."] and got[0][5] == "step"


def test_line_on_few_pages_is_kept():
    pages = {i: [[43, 100, 300, 110, "Body"]] for i in range(1, 11)}
    pages[1].append([43, 20, 300, 30, "Once only"])
    assert "Once only" in app.clean_text(app.clean_lines(pages[1], app.noise_keys(pages)))


def test_line_kinds():
    lines = [[43, 100, 300, 110, "Radiator, removing"], [43, 120, 300, 130, "1 - Radiator"],
             [55, 140, 300, 150, "❑ 5 Nm"], [43, 160, 300, 170, "Caution"], [43, 180, 300, 190, "Plain text."]]
    got = app.clean_lines(lines, set(), title="Radiator, removing")
    assert [ln[5] for ln in got] == ["heading", "legend", "note", "warning", "body"]


def test_short_manual_has_no_noise():
    pages = {1: [[43, 20, 300, 30, "Title"]], 2: [[43, 20, 300, 30, "Title"]]}
    assert app.noise_keys(pages) == set()  # fewer than 3 pages with the line: nothing can be called running


# ---- Task 4: legends and steps tied to their own figure ----
@pytest.fixture
def two_figure_pdf(tmp_path):
    """Two full-width figures, each with its legend below it (both lists start at 1), and a step under each."""
    doc = fitz.open()
    p = doc.new_page(width=595.28, height=841.89)
    p.insert_image(fitz.Rect(43, 60, 500, 300), stream=_png(457, 240))
    p.insert_text((43, 324), "1 - Radiator", fontsize=9)
    p.insert_text((43, 352), "- Remove radiator -1-.", fontsize=9)
    p.insert_image(fitz.Rect(43, 420, 500, 660), stream=_png(457, 240))
    p.insert_text((43, 684), "1 - Fan", fontsize=9)
    p.insert_text((43, 712), "- Unclip fan -1-.", fontsize=9)
    path = tmp_path / "two.pdf"
    doc.save(path)
    return path


def test_legend_beside_figure(legend_pdf):
    with fitz.open(legend_pdf) as doc:
        figs = app.figure_boxes(doc[0])
        items = app.parse_legend(doc[0], figs)
    assert items and all(it.y is not None and app.figure_for_y(figs, it.y) == 0 for it in items)


def test_two_figures_each_get_their_legend(two_figure_pdf):
    with fitz.open(two_figure_pdf) as doc:
        figs = app.figure_boxes(doc[0])
        items = app.parse_legend(doc[0], figs)
    assert [(it.name, app.figure_for_y(figs, it.y)) for it in items] == [("Radiator", 0), ("Fan", 1)]


def test_steps_find_their_figure(two_figure_pdf):
    with fitz.open(two_figure_pdf) as doc:
        figs = app.figure_boxes(doc[0])
        lines = app._page_lines(doc[0])
    ys = app.step_lines_y(["Remove radiator -1-.", "Unclip fan -1-.", "Not on the page."], lines)
    assert [app.figure_for_y(figs, y) if y is not None else None for y in ys] == [0, 1, None]


def test_figure_for_y_without_figures():
    assert app.figure_for_y([], 100.0) is None


# ---- Task 5: vector SVG pages and traced figures ----
def test_page_svg_and_trace_stored(legend_pdf, tmp_path):
    media = app.MediaStore(tmp_path / "m")
    rows = []
    with fitz.open(legend_pdf) as doc:
        ex = app.page_extras(doc[0], app.Page("o.pdf", 1, doc[0].get_text(), "", True), media, rows, None)
    svg = media._target("local", ex["svg"], "svg").read_text("utf-8")
    assert "<svg" in svg[:400]
    assert "<path" in svg and "<text" not in svg  # glyph outlines: the PDF's own font at any zoom (text is in the store)
    assert len(ex["traces"]) == 1 and ex["traces"][0]
    trace = media._target("local", ex["traces"][0], "svg").read_text("utf-8")
    assert "<svg" in trace[:400] and 'viewBox="0 0 ' in trace[:400]  # scales into the figure's box
    assert {r[3] for r in rows} >= {"page_svg", "figure_svg"}
    assert app._MIME["svg"] == "image/svg+xml"


def test_trace_figure_survives_bad_input():
    assert app.trace_figure(b"not a png") is None


# ---- Task 6: part names ----
def test_normalise_part():
    assert app.normalise_part("Radiator -1-") == "radiator"
    assert app.normalise_part("Guide Pins") == "guide pin"
    assert app.normalise_part("Left Front Body Acceleration Sensor -G341-") == "left front body acceleration sensor"
    assert app.normalise_part("  TORX®  Bolt ") == "torx bolt"
    assert app.normalise_part("Glass") == "glass"  # a word ending in "ss" keeps it
    assert "lock" in app.COMMON_PART_WORDS and "radiator" not in app.COMMON_PART_WORDS


# ---- Task 7: the catalogue written at import, and recatalogue ----
def _radiator_page(doc, rep, title, legend, steps, page_no):
    p = doc.new_page(width=595.28, height=841.89)
    p.insert_text((43, 30), "Passat CC 2009 > Edition 05.2013", fontsize=8)  # running header
    p.insert_text((43, 44), f"Rep. gr. {rep}", fontsize=8)
    p.insert_text((43, 90), title, fontsize=14)
    p.insert_image(fitz.Rect(300, 110, 550, 330), stream=_png(250, 220))
    y = 130
    for line in legend:
        if line.startswith("❑"):
            p.insert_text((55, y), "q", fontsize=9, fontname="zadb")
            p.insert_text((71, y), line[2:], fontsize=9)
        else:
            p.insert_text((43, y), line, fontsize=9)
        y += 14
    y = 400
    for st in steps:
        p.insert_text((43, y), st, fontsize=9)
        y += 14
    p.insert_text((500, 820), f"Page {page_no}", fontsize=8)  # running footer


@pytest.fixture
def radiator_manual_pdf(tmp_path):
    """The radiator/trunk case: p.1 radiator (Rep. gr. 19) whose step sends you to the lock carrier on p.3
    (Rep. gr. 50, front); p.2 the rear lid lock (Rep. gr. 55, rear) with a legend item named just "Lock"."""
    doc = fitz.open()
    _radiator_page(doc, 19, "Radiator, removing and installing", ["1 - Radiator", "2 - Bolt", "❑ 5 Nm"],
                   ["- Move lock carrier to service position, see page 3.", "- Remove bolts -2-.",
                    "- Remove radiator -1-."], 1)
    _radiator_page(doc, 55, "Rear lid lock, removing and installing", ["1 - Lock", "2 - Bolt", "❑ 20 Nm"],
                   ["- Remove lock -1-."], 2)
    _radiator_page(doc, 50, "Lock carrier, service position", ["1 - Lock carrier", "2 - Bolt"],
                   ["- Pull lock carrier forward."], 3)
    doc.set_toc([[1, "Cooling system", 1], [2, "Radiator, removing and installing", 1],
                 [1, "Bonnet and lids", 2], [2, "Rear lid lock", 2],
                 [1, "Body front", 3], [2, "Lock carrier, service position", 3]])
    path = tmp_path / "radiator.pdf"
    doc.save(path)
    return path


@pytest.fixture
def lib_with_radiator(tmp_path, embedder, radiator_manual_pdf):
    import shutil

    folder = tmp_path / "pdfs"
    folder.mkdir()
    shutil.copy(radiator_manual_pdf, folder / "radiator.pdf")
    lib = app.Library(tmp_path / "home", embedder)
    lib.index_folder(folder)
    yield lib
    lib.close()


def _page_cat(lib):
    return lib._db.execute("SELECT page, rep_gr, system, zone FROM pages ORDER BY page").fetchall()


def test_catalogue_written_at_import(lib_with_radiator):
    lib, db = lib_with_radiator, lib_with_radiator._db
    assert _page_cat(lib) == [(1, 19, "Cooling system", "engine_bay"), (2, 55, "Bonnet and lids", "rear"),
                              (3, 50, "Body front", "front")]
    assert db.execute("SELECT page, zone FROM figures ORDER BY page").fetchall() == [
        (1, "engine_bay"), (2, "rear"), (3, "front")]
    assert db.execute("SELECT COUNT(*) FROM figures WHERE section_id IS NULL").fetchone()[0] == 0
    assert db.execute("SELECT COUNT(*) FROM figures WHERE procedure_id IS NULL").fetchone()[0] == 0
    bad = db.execute("SELECT COUNT(*) FROM legend_items li JOIN figures f ON f.id=li.figure_id "
                     "WHERE f.page != li.page").fetchone()[0]
    assert bad == 0
    parts = dict(db.execute("SELECT name, zone FROM parts").fetchall())
    assert parts["radiator"] == "engine_bay" and parts["lock"] == "rear" and parts["lock carrier"] == "front"
    clean = db.execute("SELECT clean_text FROM pages WHERE page=1").fetchone()[0]
    assert "Passat CC 2009" not in clean and "Page 1" not in clean and "Radiator" in clean
    assert db.execute("SELECT COUNT(*) FROM pages WHERE svg_sha IS NULL").fetchone()[0] == 0
    assert db.execute("SELECT value FROM meta WHERE key='catalogue_version'").fetchone()[0] == str(app.CATALOGUE_VERSION)
    assert not lib.catalogue_outdated()


def test_recatalogue_restores_from_the_store_without_the_pdf(lib_with_radiator, tmp_path):
    lib = lib_with_radiator
    w = lib._writer()
    w.execute("UPDATE pages SET rep_gr=NULL, system=NULL, zone=NULL, svg_sha=NULL, clean_text=NULL")
    w.execute("UPDATE figures SET zone=NULL, section_id=NULL")
    w.execute("DELETE FROM parts")
    w.execute("DELETE FROM meta WHERE key='catalogue_version'")
    assert lib.catalogue_outdated()
    lib.pdf_path("radiator.pdf").rename(tmp_path / "moved.pdf")
    got = lib.recatalogue()
    assert got == {"manuals": 1, "pages": 3, "svg_skipped": 1}
    assert _page_cat(lib)[1] == (2, 55, "Bonnet and lids", "rear")
    assert lib._db.execute("SELECT zone FROM parts WHERE name='radiator'").fetchone()[0] == "engine_bay"
    assert not lib.catalogue_outdated()


def test_unknown_repair_group_is_flagged_not_guessed(lib_with_radiator):
    lib = lib_with_radiator
    w = lib._writer()
    w.execute("DELETE FROM systems WHERE rep_gr=55")
    lib.recatalogue()
    assert _page_cat(lib)[1][1:3] == (55, None)
    reasons = [r[0] for r in lib._db.execute("SELECT reason FROM catalogue_flags WHERE state='open'")]
    assert any("55" in r for r in reasons)


def test_warm_up_recatalogues_an_outdated_store():
    import types

    calls = []
    lib = types.SimpleNamespace(warm=lambda: 0, catalogue_outdated=lambda: True,
                                recatalogue=lambda: calls.append(1) or {"manuals": 1, "pages": 3, "svg_skipped": 0})
    times = app.Core.warm_up(types.SimpleNamespace(library=lib))
    assert calls == [1] and "catalogue" in times
    lib.catalogue_outdated = lambda: False
    app.Core.warm_up(types.SimpleNamespace(library=lib))
    assert calls == [1]


# ---- Task 8: the picture picker ----
STEP_LOCK = "Move lock carrier to service position, see page 3."


def test_radiator_steps_never_get_the_rear_lid(lib_with_radiator):
    for part in ["Lock carrier", "Move lock carrier to service position", "Bolt", "Radiator", "Remove the lock",
                 "Lock"]:
        got = app.pick_figure(lib_with_radiator, "radiator.pdf", 1, part, STEP_LOCK)
        assert got is None or got["page"] != 2, part


def test_cross_reference_page_allowed(lib_with_radiator):
    got = app.pick_figure(lib_with_radiator, "radiator.pdf", 1, "Lock carrier", STEP_LOCK)
    assert got["page"] == 3 and got["why"] == "cross_ref" and got["item"]["name"] == "Lock carrier"


def test_procedure_figure_first(lib_with_radiator):
    got = app.pick_figure(lib_with_radiator, "radiator.pdf", 1, "Remove bolts", "Remove bolts -2-.")
    assert (got["page"], got["why"], got["item"]["name"]) == (1, "step", "Bolt")


def test_rear_lid_question_gets_the_rear_lid(lib_with_radiator):
    got = app.pick_figure(lib_with_radiator, "radiator.pdf", 2, "Lock", "Remove lock -1-.")
    assert got["page"] == 2


def test_no_page_uses_the_area_of_the_part(lib_with_radiator):
    got = app.pick_figure(lib_with_radiator, "radiator.pdf", None, "Radiator", "")
    assert got["page"] == 1 and got["why"] == "area"
    assert app.area_for(lib_with_radiator, "Remove the radiator")["zone"] == "engine_bay"
    assert app.area_for(lib_with_radiator, "Adjust the gizmo") is None


def test_common_word_alone_does_not_match():
    assert app._name_score("Remove the lock carrier", "Lock") < 0.5
    assert app._name_score("Remove bolts", "Bolt") >= 0.5
    assert app._name_score("Move lock carrier to service position", "Lock carrier") >= 0.5
    assert app._name_score("Remove the radiator from the car", "Radiator") >= 0.5


def test_manual_without_bookmarks_uses_nearby_pages(lib_with_radiator):
    lib = lib_with_radiator
    w = lib._writer()
    w.execute("UPDATE procedures SET section_id=NULL")
    w.execute("UPDATE figures SET section_id=NULL")
    got = app.pick_figure(lib, "radiator.pdf", 3, "Bolt", "")  # p.3 has a Bolt; p.2's rear-lid Bolt is another area
    assert got["page"] == 3
    got = app.pick_figure(lib, "radiator.pdf", 1, "Lock", "")
    assert got is None or got["page"] != 2


# ---- Task 9: search by area; the catalogue tool ----
def test_search_ranks_the_question_area_first(lib_with_radiator):
    hits = app.Library.search(lib_with_radiator, "radiator lock carrier bolt", k=8)
    pages = [h.page for h in hits]
    if 2 in pages:  # the rear-lid page may appear (it has a bolt), but never above the radiator or lock carrier
        assert all(pages.index(2) > pages.index(p) for p in (1, 3) if p in pages)
    assert {h.zone for h in hits if h.page == 1} == {"engine_bay"} and hits[0].system


def test_search_zone_filter(lib_with_radiator):
    hits = lib_with_radiator.search("bolt lock", k=8, zones=["rear"])
    assert hits and {h.page for h in hits} == {2}
    assert all(h.page == 1 for h in lib_with_radiator.search("radiator bolt", k=8, systems=["Cooling system"]))


def test_area_parts_prefers_the_longer_name(lib_with_radiator):
    got = [p["part"] for p in app.area_parts(lib_with_radiator, "radiator lock carrier")]
    assert got == ["lock carrier", "radiator"]  # "lock" (rear lid) is inside "lock carrier": not counted


def test_catalogue_table_of_contents(lib_with_radiator):
    toc = lib_with_radiator.catalogue()
    secs = toc["manuals"][0]["sections"]
    assert toc["manuals"][0]["file"] == "radiator.pdf"
    assert [s["title"] for s in secs][:2] == ["Cooling system", "Radiator, removing and installing"]
    assert secs[0]["pages"] == [1, 1] and secs[0]["system"] == "Cooling system"


def test_catalogue_section_and_page(lib_with_radiator):
    lib = lib_with_radiator
    sid = [s for s in lib.catalogue()["manuals"][0]["sections"] if s["title"] == "Rear lid lock"][0]["id"]
    sec = lib.catalogue(file="radiator.pdf", section=sid)
    assert [(p["page"], p["zone"], p["figures"]) for p in sec["pages"]] == [(2, "rear", 1)]
    pg = lib.catalogue(file="radiator.pdf", page=2)
    assert pg["zone"] == "rear" and pg["system"] == "Bonnet and lids"
    assert pg["figures"][0]["parts"] == ["Lock", "Bolt"] and pg["steps"] == ["Remove lock -1-."]
    assert {"item": "2", "value": "20 Nm"} in pg["specs"]


def test_catalogue_tool_is_offered(lib_with_radiator):
    tools = {t.name: t for t in app.store_tools(lib_with_radiator)}
    assert "catalogue" in tools
    text = tools["catalogue"].run({"file": "radiator.pdf", "page": 1}, None).text
    assert "Cooling system" in text and "engine_bay" in text and "Radiator" in text
    toc = tools["catalogue"].run({}, None).text
    assert "radiator.pdf" in toc and "Rear lid lock" in toc


def test_search_tool_shows_the_area(lib_with_radiator):
    tools = {t.name: t for t in app.store_tools(lib_with_radiator)}
    out = tools["search"].run({"query": "radiator"}, None).text
    assert "Cooling system · engine_bay" in out


def test_trace_keeps_one_pixel_lines():
    import io

    from PIL import Image, ImageDraw

    img = Image.new("L", (900, 300), 255)
    d = ImageDraw.Draw(img)
    for x in range(0, 780, 60):  # 13 separate thin diagonal lines, like a scan of manual line art
        d.line((x, 0, x + 120, 300), fill=0, width=1)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    svg = app.trace_figure(buf.getvalue())
    import re
    shapes = len(re.findall(r"M\s*-?[\d.]", svg))
    assert shapes >= 13, shapes  # a trace that loses lines would show a drawing missing parts
    assert 'viewBox="0 0 1800 600"' in svg[:400] and 'width="900" height="300"' in svg[:400]


# ---- Task 11: the radiator case end to end, through the server the UI calls ----
@pytest.fixture
def radiator_server(tmp_path, monkeypatch, embedder, radiator_manual_pdf):
    import shutil

    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path / "home"))
    folder = tmp_path / "pdfs"
    folder.mkdir()
    shutil.copy(radiator_manual_pdf, folder / "radiator.pdf")
    core = app.Core(home=tmp_path / "home")
    core.library = app.Library(tmp_path / "home", embedder)
    core.library.index_folder(folder)
    srv = app.Server(core, app.ui_dir())
    base = srv.start().split("/?")[0]
    yield srv, base
    srv.stop()
    core.library.close()


def test_radiator_answer_never_shows_the_trunk(radiator_server):
    import requests

    srv, base = radiator_server
    h = {app.TOKEN_HEADER: srv.token}
    # the steps of a radiator answer, as a model writes them (title as the part, page cited or not)
    steps = [("Move lock carrier to service position", STEP_LOCK, 1), ("Remove bolts", "Remove bolts -2-.", 1),
             ("Remove radiator", "Remove radiator -1-.", 1), ("Remove the lock", "Remove the lock.", 1),
             ("Lock", "", 1), ("Radiator", "", ""), ("Lock carrier", "", "")]
    for part, text, near in steps:
        got = requests.get(base + "/api/figure-for", params={"file": "radiator.pdf", "part": part, "near": near,
                                                             "step": text}, headers=h, timeout=60).json()["found"]
        assert got is None or got["page"] in (1, 3), (part, got and got["page"])


def test_fallback_page_is_not_the_steps_own_page(radiator_server):
    """A step that cites no page of its own: the UI falls back to the answer's first source for the manual. That
    page's area must not become the step's area (here the first source is the rear lid page, p.2)."""
    import requests

    srv, base = radiator_server
    h = {app.TOKEN_HEADER: srv.token}
    q = {"file": "radiator.pdf", "part": "Remove bolts", "near": 2, "step": "Remove bolts.", "own": 0}
    got = requests.get(base + "/api/figure-for", params=q, headers=h, timeout=60).json()["found"]
    assert got is None or got["page"] != 2
    q.update(own=1)  # when p.2 really is the step's page (a rear lid job), its figure is the right one
    got = requests.get(base + "/api/figure-for", params=q, headers=h, timeout=60).json()["found"]
    assert got and got["page"] == 2
