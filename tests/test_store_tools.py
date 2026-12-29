"""Store tools (v0.4 Stage 7 P1, Task 7): open, get_spec, get_table next to the v0.3 tools, and evidence ids."""
import shutil

import pymupdf as fitz
import pytest

import app
from conftest import ScriptedModel, _call
from test_pages import legend_pdf  # noqa: F401  (fixture)


@pytest.fixture
def lib(tmp_path, embedder, legend_pdf, _sample_pdf):  # noqa: F811
    folder = tmp_path / "pdfs"
    folder.mkdir()
    shutil.copy(legend_pdf, folder / "legend.pdf")
    shutil.copy(_sample_pdf, folder / "sample.pdf")
    doc = fitz.open()
    p = doc.new_page()
    p.insert_textbox(fitz.Rect(72, 72, 520, 400), "Torque values\n- Tighten the wheel bolts to 120 Nm.", fontsize=11)
    doc.save(folder / "wheels.pdf")
    doc.close()
    lib = app.Library(tmp_path / "home", embedder)
    lib.index_folder(folder)
    yield lib
    lib.close()


def test_get_spec_returns_verbatim_with_citation(lib):
    out = app.GetSpecTool(lib).forward(query="guide pins")
    first = out.splitlines()[1]  # after the "Values found" heading
    assert first.startswith("[manual] (legend.pdf, p.1) 10 - Guide Pins: 30 Nm") and " spec:" in first
    rows = lib.get_spec("TORX bolt")
    assert rows[0]["value"] == "12 Nm" and rows[0]["citation"] == "(legend.pdf, p.1)" and rows[0]["checked"]
    assert lib.get_spec("wheel bolts")[0]["value"] == "120 Nm"
    assert app.GetSpecTool(lib).forward(query="flux capacitor").startswith('No specs found for "flux capacitor"')
    assert app.GetSpecTool(lib).forward(query="").startswith("No specs found")


def test_open_page_and_figure_evidence(lib):
    sid = lib.source_id("sample.pdf")
    ev = lib.open_evidence(f"pg:{sid}:2")
    assert ev["citation"] == "(sample.pdf, p.2)" and "RELAY 167" in ev["text"].upper() and ev["images"]
    fig_id = lib._db.execute("SELECT id FROM figures WHERE source_id=?", (lib.source_id("legend.pdf"),)).fetchone()[0]
    fig = lib.open_evidence(f"fig:{fig_id}")
    assert fig["citation"] == "(legend.pdf, p.1)" and "10 - Guide Pins" in fig["text"] and "30 Nm" in fig["text"]
    spec = lib.get_spec("guide pins")[0]["evidence_id"]
    assert "Guide Pins: 30 Nm" in lib.open_evidence(spec)["text"]
    step_id = lib._db.execute("SELECT id FROM steps").fetchone()[0]
    assert "Tighten the wheel bolts to 120 Nm." in lib.open_evidence(f"step:{step_id}")["text"]
    out = app.OpenEvidenceTool(lib).forward(evidence_id=f"pg:{sid}:1")
    assert out.startswith("[manual] (sample.pdf, p.1)\n") and "caliper" in out
    for bad in ("pg:999:1", "nope", "fig:x", "", "tbl:0"):
        assert app.OpenEvidenceTool(lib).forward(evidence_id=bad).startswith("No evidence")
    assert app.GetTableTool(lib).forward(evidence_id=f"pg:{sid}:1").startswith("get_table takes a table id")


def test_search_tool_shows_tier_and_evidence_id(lib):
    out = app.SearchManualsTool(lib).forward(query="caliper guide bolts")
    sid = lib.source_id("sample.pdf")
    assert f"[manual · pg:{sid}:1]" in out.splitlines()[0]


def test_agent_has_store_tools_and_aliases_still_work(lib):
    ag = app.build_agent(lib)
    assert {"search", "read_page", "list_sources", "open", "get_spec", "get_table"} <= set(ag.tools)
    assert {"search_manuals", "list_manuals"} <= set(ag.alias)
    m = ScriptedModel(answer="Loosen guide bolts (sample.pdf, p.1)")
    m.script = [("search_manuals", {"query": "caliper"}), ("read_page", {"file": "sample.pdf", "page": 1}),
                ("final_answer", {"answer": "Loosen guide bolts (sample.pdf, p.1)"})]  # v0.3 tool names still answer
    evs = list(ag.run(m, [{"role": "user", "content": "how to remove caliper"}]))
    assert [e.text for e in evs if e.kind == "tool_start"] == ["search_manuals", "read_page"]
    assert evs[-1].kind == "answer" and "sample.pdf, p.1" in evs[-1].text


def test_open_counts_as_reading_the_page(tmp_path, monkeypatch, embedder, _sample_pdf):
    """A step citing a page the model opened with open(pg:..) passes the page check, like read_page."""
    import json

    from conftest import ScriptedModel as SM

    home = tmp_path / "home"
    monkeypatch.setenv("SMOLAGENT_HOME", str(home))
    folder = tmp_path / "pdfs"
    folder.mkdir()
    shutil.copy(_sample_pdf, folder / "sample.pdf")
    lib = app.Library(home, embedder)
    lib.index_folder(folder)
    sid = lib.source_id("sample.pdf")
    lib.close()
    answer = {"kind": "howto", "title": "Remove the caliper", "intro": "From the manual.",
              "steps": [{"title": "Loosen the guide bolts", "text": "Loosen the two caliper guide bolts.",
                         "page": {"file": "sample.pdf", "page": 1}}]}
    m = SM(json.dumps(answer))
    m.script = [("search_manuals", {"query": "caliper"}), ("open", {"evidence_id": f"pg:{sid}:1"}),
                ("final_answer", {"answer": json.dumps(answer)})]
    core = app.Core(home=home, model=m)
    evs = list(core.ask("caliper?", core.new_session(), structured=True))
    assert evs[-1].kind == "answer", evs
    assert f"opened pg:{sid}:1" in [e.text for e in evs if e.kind == "step"]
    step = evs[-1].data["steps"][0]
    assert step["page"] == {"file": "sample.pdf", "page": 1} and step["unverified"] is False
    core.library.close()


@pytest.fixture
def torque_lib(tmp_path, embedder):
    """The page layouts behind the wrong answers of 2026-12-22 (wheel bolts "8 Nm", spark plugs "5-50 Nm")."""
    folder = tmp_path / "pdfs"
    folder.mkdir()
    pages = ["Wheel Speed Sensor\nInsert the speed sensor into the hole in the wheel bearing\n"
             "housing and tighten the bolt to 8 Nm.",
             "Tightening the Wheel Bolts\nTighten wheel bolts in diagonal sequence to the following\n"
             "tightening torque.\nTightening specification: 120 Nm",
             "2.0L TFSI Engines\nSpecial tools and workshop equipment required\nSpark Plug Removal Tool -3122 B-\n"
             "Torque Wrench 5-50 Nm -VAG1331-\nFor spark plug tightening torque, refer to Engine Mechanical."]
    doc = fitz.open()
    for text in pages:
        doc.new_page().insert_textbox(fitz.Rect(72, 72, 520, 400), text, fontsize=11)
    doc.save(folder / "torque.pdf")
    doc.close()
    lib = app.Library(tmp_path / "home", embedder, parser_mode="legacy")
    lib.index_folder(folder)
    yield lib
    lib.close()


@pytest.mark.parametrize("query", ["wheel bolts", "wheel bolt torque", "tightening torque for the wheel bolts"])
def test_get_spec_puts_the_named_part_first(torque_lib, query):
    top = torque_lib.get_spec(query)[0]
    assert (top["value"], top["page"]) == ("120 Nm", 2)
    assert "Tighten wheel bolts" in top["context"]  # what the value is for travels with it
    assert "[printed under: " in app.GetSpecTool(torque_lib).forward(query=query)


def test_get_spec_shows_which_version_a_value_is_for(torque_lib):
    """The same bolt has another torque on each brake version, and only the heading says which is which."""
    with torque_lib._lock:
        sid = torque_lib._db.execute("SELECT id FROM sources WHERE status='ok'").fetchone()[0]
        for title, value in (("Overview - Front Brakes FN 3", "200 Nm"), ("Overview - Front Brakes FNR-G", "190 Nm")):
            sec = torque_lib._db.execute("INSERT INTO sections (source_id, title, level) VALUES (?, ?, 1)",
                                         (sid, title)).lastrowid
            torque_lib._db.execute("INSERT INTO specs (source_id, section_id, page, item, part, value, unit, notes, "
                                   "checked, method) VALUES (?, ?, 1, '7', 'Ribbed Bolt', ?, 'Nm', '', 1, 'legend')", (sid, sec, value))
    for query, value, name in (("ribbed bolt FNR-G", "190 Nm", "FNR-G"), ("ribbed bolt FN3", "200 Nm", "FN 3")):
        assert torque_lib.get_spec(query)[0]["value"] == value
        first = app.GetSpecTool(torque_lib).forward(query=query).splitlines()[1]
        assert f"{value} [section: Overview - Front Brakes {name}]" in first
    out = app.GetSpecTool(torque_lib).forward(query="ribbed bolt FNR-G")
    assert out.index("190 Nm") < out.index("Values NOT marked FNR-G") < out.index("200 Nm")


def test_get_spec_never_offers_a_torque_wrench_range_or_engine_size(torque_lib):
    rows = torque_lib.get_spec("spark plug torque wrench TFSI engine")
    assert not {"5-50 Nm", "2.0L"} & {r["value"] for r in rows}


def test_get_spec_tool_always_shows_the_best_pages(torque_lib):
    out = app.GetSpecTool(torque_lib).forward(query="spark plug tightening torque")
    pages = out[out.index("Manual pages that match best:"):]
    assert "refer to Engine Mechanical" in pages and "(torque.pdf, p.3)" in pages
    assert "if the manuals don't give the value, say so" in out


def test_a_torque_question_gets_only_torques(torque_lib):
    with torque_lib._lock:
        sid = torque_lib._db.execute("SELECT id FROM sources WHERE status='ok'").fetchone()[0]
        torque_lib._db.execute("INSERT INTO specs (source_id, page, item, part, value, unit, notes, checked, method) "
                               "VALUES (?, 1, '', 'Cylinder head coil', '30 mm', 'mm', '', 1, 'legend')", (sid,))
    assert "30 mm" in {r["value"] for r in torque_lib.get_spec("cylinder head coil")}
    assert "30 mm" not in {r["value"] for r in torque_lib.get_spec("cylinder head coil torque")}


def test_a_code_matches_only_as_its_own_word():
    assert app._names_code("Overview - Front Brakes FN 3", ["FN3"]) and app._names_code("Brakes FNR-G", ["FNR-G"])
    assert not app._names_code("Oil Filter, 2.0L TFSI", ["FSI"]) and not app._names_code("M140", ["M14"])


def test_spec_filters_keep_real_values():
    assert app._is_tool_range("Torque Wrench 5-50 Nm -VAG1331-", "5-50 Nm")
    assert not app._is_tool_range("Tighten to 50 Nm with Torque Wrench 5-50 Nm", "50 Nm")
    assert app._is_engine_size("Oil Filter, 2.0L TFSI", "2.0L", "L")
    assert not app._is_engine_size("Oil capacity 4.6L with filter", "4.6L", "L")
