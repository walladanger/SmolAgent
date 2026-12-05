"""Car-system tags on manual pages and the system filter on search (roadmap Stage 10b, first part, owner
2026-12-05: "just build"). The owner's failure: a radiator how-to came back with a trunk-removal figure."""
import shutil
import sqlite3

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


RADIATOR = ("Radiator, removing and installing\n"
            "Drain coolant. Remove the radiator fan and fan shroud. Disconnect the upper coolant hose and the lower "
            "coolant hose from the radiator. Remove radiator from below.\nTighten the radiator bolts to 5 Nm.")
THERMOSTAT = ("Coolant thermostat, removing and installing\nDrain coolant. Remove the thermostat housing. "
              "Fill up with coolant and bleed the cooling system.")
TRUNK = ("Rear lid, removing and installing\nOpen the rear lid (trunk lid). Remove the luggage compartment lid "
         "trim panel. Unbolt the hinge. Remove the rear lid from the luggage compartment.\n"
         "Remove the rear lid and set it down on a soft surface. Tighten the hinge bolts to 21 Nm.")
BUMPER = ("Front bumper cover, removing and installing\nRemove the wheel housing liner. Remove the bumper cover "
          "bolts. Pull the bumper cover off the lock carrier. Needed for radiator removal.")
COVER = "Workshop Manual\nPassat CC 2009 >\nEdition 01.2014"


@pytest.fixture
def lib(tmp_path, embedder):
    folder = tmp_path / "pdfs"
    folder.mkdir()
    _pdf(folder / "Engine_Cooling.pdf", [COVER, RADIATOR, THERMOSTAT])
    _pdf(folder / "Body_Exterior.pdf", [TRUNK, BUMPER])
    lib = app.Library(tmp_path / "home", embedder)
    lib.index_folder(folder)
    yield lib
    lib.close()


# -- rules ------------------------------------------------------------------

def test_tag_page_rules():
    assert list(app.tag_page(RADIATOR, "", "Engine Cooling")["system"]) == ["cooling"]
    trunk = app.tag_page(TRUNK, "", "Body Exterior")
    assert list(trunk["system"])[0] == "body" and "trunk" in trunk["area"]
    assert app.tag_page(COVER) == {"system": {}, "area": {}}  # too little to go on: untagged, never filtered out
    # a VW repair group number is enough on its own
    assert "brakes" in app.tag_page("Rep. Gr. 46 - see the overview")["system"]
    # "brake light" is electrical, not brakes
    assert "brakes" not in app.tag_page("Brake light switch. Brake light bulb replacement. Rear light.")["system"]


def test_query_systems():
    assert app.query_systems("how do I remove the radiator") == ["cooling"]
    assert app.query_systems("Coolant thermostat torque") == ["cooling"]
    assert app.query_systems("replace the trunk lid hinge") == ["body"]
    assert app.query_systems("front brake pads and caliper") == ["brakes"]
    assert app.query_systems("what torque for that one?") == []
    assert app.query_systems("") == []


def test_parse_systems():
    assert app.parse_systems(None) is None and app.parse_systems("") is None
    assert app.parse_systems("all") == [] and app.parse_systems("ANY") == []
    assert app.parse_systems("cooling, brakes") == ["cooling", "brakes"]
    assert app.parse_systems(["Heating and air conditioning"]) == ["hvac"]
    assert app.parse_systems("radiator") == ["cooling"]
    assert app.parse_systems("flux capacitor") is None


def test_question_systems_follow_ups():
    msgs = [{"role": "user", "content": "How do I remove the radiator?"},
            {"role": "assistant", "content": "..."},
            {"role": "user", "content": "what torque for that one?"}]
    assert app.question_systems(msgs) == ["cooling"]
    assert app.question_systems([{"role": "user", "content": "hello"}]) == []
    assert app.question_systems([{"role": "user", "content": [{"type": "text", "text": "brake caliper bolts"}]}]) \
        == ["brakes"]


# -- store --------------------------------------------------------------------

def test_import_tags_pages(lib):
    cool, body = lib.source_id("Engine_Cooling.pdf"), lib.source_id("Body_Exterior.pdf")
    tags = lambda sid, pg: [t for (t,) in lib._db.execute(  # noqa: E731
        "SELECT tag FROM page_tags WHERE source_id=? AND page=? AND kind='system' ORDER BY score DESC", (sid, pg))]
    assert tags(cool, 2)[0] == "cooling" and tags(cool, 3)[0] == "cooling"
    assert tags(body, 1)[0] == "body"
    assert "body" in tags(body, 2)  # the bumper page sits in the body manual, whatever it mentions


def test_old_store_is_tagged_on_open(lib, tmp_path):
    path = lib.db_path
    lib.close()
    conn = sqlite3.connect(path)
    conn.execute("DELETE FROM page_tags")
    conn.execute("DELETE FROM meta WHERE key='tags_version'")
    conn.commit()
    conn.close()
    conn = app.open_store(path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM page_tags").fetchone()[0] > 0
        assert conn.execute("SELECT value FROM meta WHERE key='tags_version'").fetchone()[0] == \
            str(app.SYSTEM_TAGS_VERSION)
        assert app.ensure_page_tags(conn) is False  # once only
    finally:
        conn.close()


def test_retag_keeps_other_methods(lib):
    sid = lib.source_id("Engine_Cooling.pdf")
    conn = lib._writer()
    conn.execute("INSERT INTO page_tags(source_id, page, kind, tag, score, method) VALUES(?,?,?,?,?,?)",
                 (sid, 2, "system", "engine", 0.4, "owner"))
    conn.execute("BEGIN")
    app.retag_pages(conn, sid)
    conn.execute("COMMIT")
    assert conn.execute("SELECT COUNT(*) FROM page_tags WHERE method='owner'").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM page_tags WHERE method='rule' AND source_id=?",
                        (sid,)).fetchone()[0] >= 2


# -- search -------------------------------------------------------------------

def test_search_keeps_to_the_system(lib):
    allhits = lib.search("remove and install, tighten the bolts", k=10)
    assert {h.file for h in allhits} == {"Engine_Cooling.pdf", "Body_Exterior.pdf"}
    hits = lib.search("remove and install, tighten the bolts", k=10, systems=["cooling"])
    assert hits and {h.file for h in hits} <= {"Engine_Cooling.pdf"} | {
        h.file for h in hits if not h.systems}  # cooling pages and untagged ones only
    assert all("cooling" in h.systems or not h.systems for h in hits)
    assert hits.systems == ["cooling"] and hits.hidden >= 1 and not hits.relaxed
    assert all(h.file != "Body_Exterior.pdf" for h in hits)


def test_search_relaxes_when_nothing_matches(lib):
    hits = lib.search("rear lid hinge", k=5, systems=["transmission"])
    assert hits and hits.relaxed and hits.hidden == 0
    assert hits[0].file == "Body_Exterior.pdf"


def test_search_without_systems_is_unchanged(lib):
    hits = lib.search("rear lid hinge", k=5)
    assert isinstance(hits, list) and hits.systems == [] and not hits.relaxed and hits[0].systems


def test_radiator_question_never_gets_the_trunk_page(lib):
    """The owner's failure case, through the tool the model uses."""
    tool = app.SearchManualsTool(lib)
    out = tool.forward(query="radiator removal remove lid", k=8)
    assert "Engine_Cooling.pdf" in out and "Body_Exterior.pdf, p.1" not in out
    assert out.splitlines()[-1].startswith("(Kept to car system: cooling, from the search words.")
    assert "left out" in out.splitlines()[-1] and 'system="all"' in out.splitlines()[-1]
    # the model can ask for the bumper step of a radiator job explicitly
    body = tool.forward(query="bumper cover removal", system="body")
    assert "Body_Exterior.pdf" in body and "as asked" in body.splitlines()[-1]
    # and see everything
    every = tool.forward(query="remove lid radiator", system="all")
    assert "Kept to" not in every and "Body_Exterior.pdf" in every


def test_tool_uses_the_question_when_the_search_words_name_no_system(lib):
    tool = app.SearchManualsTool(lib)
    out = tool.forward(query="remove and install, tighten the bolts", context=["cooling"])
    assert "from the question" in out.splitlines()[-1] and "Body_Exterior.pdf" not in out
    hit_lines = [ln for ln in out.splitlines() if ln.startswith("[")]
    assert hit_lines and all("[cooling" in ln or "] [" in ln for ln in hit_lines)


def test_loop_passes_question_systems_to_search(lib):
    from conftest import ScriptedModel

    ag = app.build_agent(lib)
    m = ScriptedModel(answer="Drain coolant (Engine_Cooling.pdf, p.2)")
    m.script = [("search", {"query": "remove and install, tighten the bolts"}),
                ("final_answer", {"answer": "Drain coolant (Engine_Cooling.pdf, p.2)"})]
    evs = list(ag.run(m, [{"role": "user", "content": "How do I take the radiator out?"}]))
    ends = [e for e in evs if e.kind == "tool_end"]
    assert ends and "cooling" in (ends[0].text + str(ends[0].data))


def test_tool_summary_names_the_system():
    text = "[1] (a.pdf, p.2) [text] [manual · pg:1:2] [cooling] x\n(Kept to car system: cooling, from the search words.)"
    assert app.tool_summary("search", text) == "1 hit · cooling"
    assert app.tool_summary("search", "[1] (a.pdf, p.2) [text] [manual · pg:1:2] x") == "1 hit"
