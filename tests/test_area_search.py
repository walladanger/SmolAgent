"""Search keeps to the area of the car (Stage 10b, T10b.0a, owner 2026-12-06): T10b.0's search extras rebuilt on
catalogue v2's zones and systems. The owner's report: a radiator answer showed the rear-lid figure."""
import app
from conftest import ScriptedModel
from test_catalogue import lib_with_radiator, radiator_manual_pdf  # noqa: F401  (fixtures)


def _pages(out: str) -> set[int]:
    import re
    return {int(m) for m in re.findall(r"\(radiator\.pdf, p\.(\d+)\)", out)}


def test_radiator_search_leaves_out_the_rear_lid(lib_with_radiator):  # noqa: F811
    out = app.SearchManualsTool(lib_with_radiator).forward(query="radiator lock bolt")
    assert 2 not in _pages(out) and 1 in _pages(out)
    last = out.splitlines()[-1]
    assert last.startswith("(Kept to area: engine bay, front, from the search words.") and 'zone="all"' in last


def test_follow_up_keeps_the_question_area(lib_with_radiator):  # noqa: F811
    tool = app.SearchManualsTool(lib_with_radiator)
    out = tool.forward(query="bolt", questions=["what torque for that one?", "How do I remove the radiator?"])
    assert 2 not in _pages(out) and "from the question" in out.splitlines()[-1]
    assert "left out" in out.splitlines()[-1]


def test_zone_all_and_explicit_zone(lib_with_radiator):  # noqa: F811
    tool = app.SearchManualsTool(lib_with_radiator)
    every = tool.forward(query="bolt", zone="all", questions=["How do I remove the radiator?"])
    assert "Kept to" not in every and 2 in _pages(every)
    rear = tool.forward(query="bolt lock", zone="rear")
    assert _pages(rear) == {2} and "as asked" in rear.splitlines()[-1]
    sysd = tool.forward(query="bolt lock", system="55")
    assert _pages(sysd) == {2} and "Bonnet and lids" in sysd.splitlines()[-1]


def test_relaxes_when_nothing_matches(lib_with_radiator):  # noqa: F811
    out = app.SearchManualsTool(lib_with_radiator).forward(query="radiator", zone="roof")
    assert _pages(out) and out.splitlines()[-1] == "(Nothing matched in roof, so every area of the car is shown.)"


def test_no_area_no_filter_line(lib_with_radiator):  # noqa: F811
    out = app.SearchManualsTool(lib_with_radiator).forward(query="bolt")
    assert "Kept to" not in out and "Nothing matched" not in out


def test_loop_passes_the_question_to_search(lib_with_radiator):  # noqa: F811
    ag = app.build_agent(lib_with_radiator)
    m = ScriptedModel(answer="Drain the coolant (radiator.pdf, p.1)")
    m.script = [("search", {"query": "bolt"}), ("final_answer", {"answer": "Drain the coolant (radiator.pdf, p.1)"})]
    evs = list(ag.run(m, [{"role": "user", "content": "How do I take the radiator out?"}]))
    end = next(e for e in evs if e.kind == "tool_end")
    assert "engine bay" in end.text + str(end.data)


def test_user_questions_and_summary():
    msgs = [{"role": "user", "content": "radiator?"}, {"role": "assistant", "content": "x"},
            {"role": "user", "content": [{"type": "text", "text": "and the torque"}]}]
    assert app.user_questions(msgs) == ["and the torque", "radiator?"]
    text = "[1] (a.pdf, p.2) [text] [manual · pg:1:2] [Cooling system · engine_bay] x\n" \
           "(Kept to area: engine bay, front, from the search words.)"
    assert app.tool_summary("search", text) == "1 hit · engine bay, front"
    assert app.tool_summary("search", "[1] (a.pdf, p.2) [text] x") == "1 hit"
