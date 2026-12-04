"""Stage 9: two-model check: consensus (both answer, diff, debate with page quotes) and review."""
import json

import pymupdf as fitz
import pytest
from conftest import ChatMessage  # noqa: E402

import app
from conftest import ScriptedModel, _call


class Debater(ScriptedModel):
    """Scripted agent run, then plain-text replies for the debate / review calls (no tools offered)."""

    def __init__(self, answer, replies):
        super().__init__(answer)
        self.script = [("read_page", {"file": "torque.pdf", "page": 1}), ("final_answer", {"answer": answer})]
        self.replies = list(replies)
        self.prompts = []

    def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kw):
        if tools_to_call_from is None and self.replies:
            self.prompts.append(messages[0]["content"][0]["text"] if isinstance(messages[0], dict) else "")
            return ChatMessage(role="assistant", content=self.replies.pop(0))
        name, args = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return _call(name, args, self.calls)


def _answer(nm, title="Tighten the guide pins", extra_steps=()):
    return json.dumps({"kind": "howto", "title": "Fit the caliper", "intro": "Two steps.",
                       "steps": [{"title": "Hang the caliper", "text": "Hang the caliper on wire.",
                                  "page": {"file": "torque.pdf", "page": 1}},
                                 {"title": title, "text": f"Tighten both guide pins to {nm} Nm.",
                                  "page": {"file": "torque.pdf", "page": 1}, "chips": [f"{nm} Nm"]},
                                 *extra_steps]})


@pytest.fixture
def torque_core(tmp_path, monkeypatch, embedder):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path / "home"))
    folder = tmp_path / "pdfs"
    folder.mkdir()
    doc = fitz.open()
    p = doc.new_page()
    p.insert_textbox(fitz.Rect(72, 72, 520, 300), "Guide pin to brake carrier: 30 Nm\nHang the brake caliper on wire.",
                     fontsize=11)
    doc.save(folder / "torque.pdf")
    lib = app.Library(tmp_path / "home", embedder)
    lib.index_folder(folder)

    def make(a, b, mode="consensus"):
        core = app.Core(home=tmp_path / "home", models_by_role={"thorough": a, "quick": a, "check": b})
        core.library = lib
        core.settings = app.replace(core.settings, check_mode=mode, check_model="partner-1")
        return core

    yield make
    lib.close()


def _run(core, q="how do I fit the caliper guide pins"):
    return list(core.ask(q, app.ChatSession(), "thorough", structured=True))


def test_diff_finds_the_differing_value():
    da, db = json.loads(_answer(30)), json.loads(_answer(35))
    d = app.diff_answers(da, db)
    assert len(d) == 1 and d[0]["step"] == 2 and d[0]["a"]["show"] == "30 Nm" and d[0]["b"]["show"] == "35 Nm"
    assert app.diff_answers(da, json.loads(_answer(30))) == []


def test_vote_needs_a_real_quote_with_the_number():
    d = app.diff_answers(json.loads(_answer(30)), json.loads(_answer(35)))[0]
    texts = {("torque.pdf", 1): "Guide pin to brake carrier: 30 Nm"}
    assert app.vote_supported({"keep": 1, "quote": "brake carrier: 30 Nm"}, d, texts)
    assert not app.vote_supported({"keep": 2, "quote": "brake carrier: 30 Nm"}, d, texts)  # quote lacks 35
    assert not app.vote_supported({"keep": 2, "quote": "brake carrier: 35 Nm"}, d, texts)  # not on the page
    assert not app.vote_supported({"keep": 3, "quote": "x"}, d, texts)


def test_consensus_resolves_to_the_page_backed_value(torque_core):
    vote = json.dumps({"keep": 1, "quote": "Guide pin to brake carrier: 30 Nm", "page": 1})
    a = Debater(_answer(30), [vote])
    b = Debater(_answer(35), [json.dumps({"keep": 2, "quote": "made up 35 Nm", "page": 1})])
    evs = _run(torque_core(a, b))
    ans = [e for e in evs if e.kind == "answer"][0]
    ag = ans.data["agreement"]
    assert ans.header.startswith("Consensus · ") and "partner-1" in ans.header
    assert ag["resolved"][0]["chosen"] == "30 Nm" and ag["resolved"][0]["rounds"] == 1 and not ag["unresolved"]
    assert "30 Nm" in ans.data["steps"][1]["text"] and ag["agreed"] == [1]
    assert any(e.kind == "step" and e.text.startswith("[partner-1] ") for e in evs)
    assert "Version 1: 30 Nm" in a.prompts[0] and "Guide pin to brake carrier" in a.prompts[0]


def test_consensus_takes_the_second_models_version_when_the_page_backs_it(torque_core):
    vote = json.dumps({"keep": 2, "quote": "Guide pin to brake carrier: 30 Nm", "page": 1})
    a = Debater(_answer(35), [vote])
    b = Debater(_answer(30), [vote])
    ans = [e for e in _run(torque_core(a, b)) if e.kind == "answer"][0]
    assert "30 Nm" in ans.data["steps"][1]["text"] and ans.data["agreement"]["resolved"][0]["chosen"] == "30 Nm"


def test_unresolvable_difference_shows_both(torque_core):
    junk = json.dumps({"keep": 1, "quote": "nothing like the page"})
    a = Debater(_answer(35), [junk] * 3)
    b = Debater(_answer(40), [junk] * 3)
    ans = [e for e in _run(torque_core(a, b)) if e.kind == "answer"][0]
    un = ans.data["agreement"]["unresolved"]
    assert len(un) == 1 and un[0]["a"] == "35 Nm" and un[0]["b"] == "40 Nm"
    assert "Models disagree: 35 Nm vs 40 Nm" in ans.data["steps"][1]["chips"]
    assert len(a.prompts) == 3  # three rounds, then it gives up


def test_one_model_failing_still_answers(torque_core):
    a = Debater(_answer(30), [])
    b = app.Core  # placeholder replaced below
    from conftest import RaisingModel

    b = RaisingModel(RuntimeError("out of memory"))
    ans = [e for e in _run(torque_core(a, b)) if e.kind == "answer"][0]
    assert "only" in ans.header and "out of memory" in ans.data["agreement"]["notes"][0]


def test_review_applies_only_quoted_corrections(torque_core):
    fix = {"corrections": [{"step": 2, "old": "35 Nm", "new": "30 Nm", "quote": "Guide pin to brake carrier: 30 Nm"},
                           {"step": 1, "old": "wire", "new": "rope", "quote": "invented rope"}]}
    a = Debater(_answer(35), [])
    b = Debater(_answer(35), [json.dumps(fix)])
    ans = [e for e in _run(torque_core(a, b, mode="review")) if e.kind == "answer"][0]
    ag = ans.data["agreement"]
    assert ag["mode"] == "review" and len(ag["corrections"]) == 1
    assert "30 Nm" in ans.data["steps"][1]["text"] and ans.data["steps"][1]["chips"] == ["30 Nm"]
    assert "wire" in ans.data["steps"][0]["text"] and "checked by partner-1" in ans.header
