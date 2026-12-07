"""Keyword tags as a second layer (Stage 10b, T10b.0b, owner 2026-12-06 "option 1"): the catalogue's repair group
and titles decide; page-text keywords only fill what they leave blank, and add up to two extra systems search can
match. Owner edits always win."""
import json
import shutil

import pymupdf as fitz
import pytest

import app


def _pdf(path, pages):
    doc = fitz.open()
    for text in pages:
        p = doc.new_page()
        p.insert_textbox(fitz.Rect(56, 56, 540, 780), text, fontsize=10)
    doc.save(path)
    doc.close()


GROUP_19 = ("Rep. Gr. 19\nRadiator, removing and installing\nDrain coolant. Remove the radiator fan. Remove the front "
            "bumper. Remove the bumper cover bolts. Move the bumper and lock carrier into service position. Disconnect "
            "the coolant hose. Remove the radiator.")
NO_GROUP_COOLING = ("Coolant hoses, checking\nCheck every coolant hose for cracks. Replace a coolant hose that is "
                    "brittle. Check the coolant level in the expansion tank. Bleed the cooling system.")
NO_GROUP_REAR = ("Lid adjusting\nOpen the rear lid. Adjust the rear lid hinge. The rear lid must sit flush with the "
                 "luggage compartment. Check the boot lid seal and the trunk lid lock.")
COVER = "Workshop manual\nEdition 2014"


@pytest.fixture
def lib(tmp_path, embedder):
    folder = tmp_path / "pdfs"
    folder.mkdir()
    _pdf(folder / "mixed.pdf", [GROUP_19, NO_GROUP_COOLING, NO_GROUP_REAR, COVER])
    lib = app.Library(tmp_path / "home", embedder)
    lib.index_folder(folder)
    yield lib
    lib.close()


def _rows(lib):
    return {pg: (sy, zo, json.loads(ex or "[]"), fb) for pg, sy, zo, ex, fb in lib._db.execute(
        "SELECT page, system, zone, systems_extra, filled_by FROM pages ORDER BY page")}


def test_keyword_fill_rules():
    # the rules' answer is kept; extras come from the text
    sy, zo, extra, filled = app.keyword_fill("Cooling system", "engine_bay", GROUP_19.lower(), "", True)
    assert (sy, zo, filled) == ("Cooling system", "engine_bay", []) and extra == ["Body"]
    # no repair group: keywords fill system and zone, and say so
    assert app.keyword_fill(None, None, NO_GROUP_COOLING, "") [:2] == ("Cooling system", "engine_bay")
    assert app.keyword_fill(None, None, NO_GROUP_COOLING, "")[3] == ["system", "zone"]
    # an unknown repair group is printed: the system is never guessed (the keyword system is only an extra)
    sy, _zo, extra, filled = app.keyword_fill(None, None, NO_GROUP_COOLING, "", group_printed=True)
    assert sy is None and "Cooling system" in extra and "system" not in filled
    # a passing mention is not a topic
    assert app.keyword_systems("Do not damage the radiator.") == []
    # "brake light" is not brakes
    assert all(n != "Brakes mechanical" for n, _s in app.keyword_systems("brake light brake light brake light"))


def test_pages_get_the_second_layer(lib):
    rows = _rows(lib)
    assert rows[1][:2] == ("Cooling system", "engine_bay") and rows[1][3] is None  # rules decided
    assert "Body" in rows[1][2]  # the radiator page also covers the bumper and lock carrier
    assert rows[2][:2] == ("Cooling system", "engine_bay") and rows[2][3] == "system,zone"
    assert rows[3][1] == "rear" and rows[3][0] == "Body" and "zone" in rows[3][3]
    assert rows[4] == (None, None, [], None)  # a cover page stays blank (and is never filtered out)
    figs_or_parts_ok = lib._db.execute("SELECT COUNT(*) FROM pages WHERE filled_by IS NOT NULL").fetchone()[0]
    assert figs_or_parts_ok == 2


def test_owner_edits_win(lib):
    w = lib._writer()
    w.execute("UPDATE pages SET system='Heating', zone='cabin', cat_by='owner' WHERE page=2")
    lib.recatalogue()
    assert _rows(lib)[2][:2] == ("Heating", "cabin")


def test_older_catalogue_is_redone(lib):
    w = lib._writer()
    w.execute("UPDATE pages SET systems_extra=NULL, filled_by=NULL, system=NULL, zone=NULL WHERE page=2")
    w.execute("UPDATE meta SET value='1' WHERE key='catalogue_version'")
    assert lib.catalogue_outdated()
    lib.recatalogue()
    assert _rows(lib)[2][:2] == ("Cooling system", "engine_bay") and not lib.catalogue_outdated()


def test_extra_systems_match_in_search(lib):
    hits = lib.search("bumper lock carrier service position", k=8, systems=["Body"])
    assert any(h.page == 1 and "Body" in h.systems_extra for h in hits)  # main system Cooling, extra Body
    assert all(h.system == "Body" or "Body" in h.systems_extra for h in hits)


def test_search_tool_keeps_filled_pages_in_the_area(lib):
    tool = app.SearchManualsTool(lib)
    out = tool.forward(query="check hose and seal", questions=["How do I replace the radiator?"])
    assert "(mixed.pdf, p.2)" in out and "(mixed.pdf, p.3)" not in out
    assert out.splitlines()[-1].startswith("(Kept to area: engine bay, front, from the question.")
    rear = tool.forward(query="rear lid hinge adjust")
    assert "(mixed.pdf, p.3)" in rear and "rear" in rear.splitlines()[-1]
    line = next(ln for ln in tool.forward(query="radiator bumper", zone="all").splitlines() if "(mixed.pdf, p.1)" in ln)
    assert "also Body" in line
