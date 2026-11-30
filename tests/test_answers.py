"""Stage 3: structured answers for the HTML UI."""
import json

import app
from conftest import ScriptedModel

COUNTS = {"Brake_System.pdf": 124, "sample.pdf": 2}
READ = {("Brake_System.pdf", 44), ("Brake_System.pdf", 45)}

GOOD = {
    "kind": "howto", "title": "Replacing the front brake pads", "intro": "Eight steps.",
    "steps": [
        {"title": "Undo both guide pins", "text": "Loosen both guide pins.", "page": {"file": "Brake_System.pdf", "page": 44},
         "part": "guide pins", "chips": ["30 Nm on refit"], "detail": [["Tool", "Ratchet and hex bit"], ["", "x"]]},
        {"title": "Press the piston back", "text": "Use T10145.", "page": {"file": "brake_system", "page": 45}},
        {"title": "Refit", "text": "Reverse.", "page": {"file": "Brake_System.pdf", "page": 999}},
        {"title": "Check", "text": "Pump the pedal.", "page": {"file": "Brake_System.pdf", "page": 46}},
    ],
    "kit": {"tools": [{"name": "Torque wrench 5 to 50 Nm (VAG 1331)", "steps": [1, 9, "2"]}, {"name": ""}],
            "fasteners": [{"qty": 2, "type": "Guide pin", "note": "30 Nm", "step": 1,
                           "page": {"file": "Brake_System.pdf", "page": 44}},
                          {"qty": "lots", "type": "Cap", "step": 12}]},
}


def test_parse_valid_answer():
    a = app.parse_answer(json.dumps(GOOD), COUNTS, READ)
    assert a["structured"] and a["kind"] == "howto" and len(a["steps"]) == 4
    s1, s2, s3, s4 = a["steps"]
    assert s1["page"] == {"file": "Brake_System.pdf", "page": 44} and not s1["unverified"]
    assert s1["detail"] == [["Tool", "Ratchet and hex bit"]]  # empty heading dropped
    assert s2["page"]["file"] == "Brake_System.pdf"  # fuzzy file name resolved
    assert s3["page"] is None  # page 999 doesn't exist
    assert s4["unverified"]  # real page, never opened with read_page
    assert a["kit"]["tools"] == [{"name": "Torque wrench 5 to 50 Nm (VAG 1331)", "steps": [1, 2]}]
    assert a["kit"]["fasteners"][0]["qty"] == 2 and a["kit"]["fasteners"][1] == {
        "qty": 1, "type": "Cap", "note": "", "step": None, "page": None}
    assert {"file": "Brake_System.pdf", "page": 44} in a["sources"]


def test_parse_fenced_and_dict():
    fenced = "Here you go:\n```json\n" + json.dumps({"kind": "look", "title": "Torque", "value": "120 Nm"}) + "\n```"
    a = app.parse_answer(fenced, COUNTS, set())
    assert a["structured"] and a["value"] == "120 Nm" and a["kind"] == "look"
    assert app.parse_answer({"title": "X", "steps": []}, COUNTS, set())["kind"] == "look"


def test_parse_prose_fallback():
    a = app.parse_answer("Loosen the guide bolts (sample.pdf, p.1).", COUNTS, set())
    assert not a["structured"] and a["intro"].startswith("Loosen") and a["steps"] == []
    assert app.parse_answer("{broken json", COUNTS, set())["structured"] is False


def test_ask_structured_end_to_end(tmp_home, lib_with_sample):
    answer = json.dumps({"kind": "howto", "title": "Remove caliper", "intro": "Two steps.",
                         "steps": [{"title": "Undo bolts", "text": "Undo the guide bolts.",
                                    "page": {"file": "sample.pdf", "page": 1}},
                                   {"title": "Lift off", "text": "Lift the caliper.",
                                    "page": {"file": "sample.pdf", "page": 1}}]})
    model = ScriptedModel(answer)
    model.script = [("read_page", {"file": "sample.pdf", "page": 1}), ("final_answer", {"answer": answer})]
    core = app.Core(home=tmp_home, model=model)
    core.library = lib_with_sample
    events = list(core.ask("how do I remove the brake caliper", core.new_session(), structured=True))
    final = events[-1]
    assert final.kind == "answer" and final.data["structured"]
    assert [s["title"] for s in final.data["steps"]] == ["Undo bolts", "Lift off"]
    assert not final.data["steps"][0]["unverified"]
    assert any(e.kind == "step" and "read sample.pdf p.1" in e.text for e in events)


def test_ask_prose_mode_unchanged(tmp_home, lib_with_sample):
    core = app.Core(home=tmp_home, model=ScriptedModel())
    core.library = lib_with_sample
    final = list(core.ask("how do I remove the brake caliper", core.new_session()))[-1]
    assert final.kind == "answer" and final.data is None and "guide bolts" in final.text


# ---- Stage 9: consensus ----
def test_merge_answers_aligns_and_flags():
    a = {"kind": "howto", "title": "Brakes", "intro": "hi", "value": "30 Nm",
         "steps": [{"title": "Undo pins", "text": "A", "page": {"file": "sample.pdf", "page": 1}},
                   {"title": "Refit", "text": "B", "page": {"file": "sample.pdf", "page": 2}}],
         "sources": [{"file": "sample.pdf", "page": 1}]}
    b = {"kind": "howto", "title": "Brakes", "intro": "hi", "value": "35 Nm",
         "steps": [{"title": "undo pins", "text": "A", "page": {"file": "sample.pdf", "page": 1}},
                   {"title": "Bleed", "text": "C", "page": {"file": "sample.pdf", "page": 3}}],
         "sources": [{"file": "sample.pdf", "page": 3}]}
    m = app.merge_answers(a, b, "Thorough · qwen", "Check · inkling")
    assert m["consensus"] and len(m["agree"]) >= 3
    assert [s["title"] for s in m["steps"]] == ["Undo pins", "Refit", "Bleed"]
    assert m["steps"][2]["from_b"] is True
    assert any("35 Nm" in line for line in m["agree"])  # the value difference is recorded


def test_merge_answers_extra_not_at_index_zero():
    """The partner's matching step isn't always first: the extra-step detection must track b's own indices."""
    a = {"kind": "howto", "title": "Brakes", "intro": "hi",
         "steps": [{"title": "Undo pins", "text": "A", "page": {"file": "sample.pdf", "page": 1}}],
         "sources": [{"file": "sample.pdf", "page": 1}]}
    b = {"kind": "howto", "title": "Brakes", "intro": "hi",
         "steps": [{"title": "Bleed", "text": "C", "page": {"file": "sample.pdf", "page": 3}},
                   {"title": "undo pins", "text": "A", "page": {"file": "sample.pdf", "page": 1}}],
         "sources": [{"file": "sample.pdf", "page": 3}]}
    m = app.merge_answers(a, b, "Thorough · qwen", "Check · inkling")
    # "Bleed" (b index 0) is the extra; "undo pins" (b index 1) matched the lead's step
    assert [s["title"] for s in m["steps"]] == ["Undo pins", "Bleed"]
    assert m["steps"][1]["from_b"] is True


def test_ask_consensus_end_to_end(tmp_home, lib_with_sample):
    a = json.dumps({"kind": "howto", "title": "Brakes", "intro": "Steps.",
                    "steps": [{"title": "Undo pins", "text": "A", "page": {"file": "sample.pdf", "page": 1}}]})
    b = json.dumps({"kind": "howto", "title": "Brakes", "intro": "Steps.",
                    "steps": [{"title": "Undo pins", "text": "A", "page": {"file": "sample.pdf", "page": 1}},
                              {"title": "Bleed", "text": "C", "page": {"file": "sample.pdf", "page": 2}}]})
    lead = ScriptedModel(a)
    lead.script = [("read_page", {"file": "sample.pdf", "page": 1}), ("final_answer", {"answer": a})]
    check = ScriptedModel(b)
    check.script = [("read_page", {"file": "sample.pdf", "page": 1}),
                    ("read_page", {"file": "sample.pdf", "page": 2}), ("final_answer", {"answer": b})]
    core = app.Core(home=tmp_home, model=lead, models_by_role={"check": check})
    core.library = lib_with_sample
    core.set_settings(app.replace(core.get_settings(), check_mode="consensus"))
    events = list(core.ask("how do I do the brakes", core.new_session(), structured=True))
    final = [e for e in events if e.kind == "answer"][-1]
    assert final.data["consensus"] is True
    assert [s["title"] for s in final.data["steps"]] == ["Undo pins", "Bleed"]
