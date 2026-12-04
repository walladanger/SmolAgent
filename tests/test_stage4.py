"""Roadmap v0.4 Stage 4: free chat in Markdown (D2), step cards on demand with source tiers (D8), job help, the
flow diagram built from the steps and layout/wiring diagrams from a spec (D9), job sheets, history summaries."""
import json
import time

import pytest
import requests

import app
from app import Delta
from test_live import DONE, LiveBackend, _read

JOB_MD = """Here's the job:

1. Undo the two guide bolts (sample.pdf, p.1).
2. Lift the caliper off and hang it up (general knowledge).

| Fastener | Torque | Source |
|---|---|---|
| Guide bolt | 30 Nm | sample.pdf p.1 |"""

CARDS = {"kind": "howto", "title": "Remove the caliper", "intro": "Two bolts.",
         "steps": [{"title": "Undo the guide bolts", "text": "Undo both.", "page": {"file": "sample.pdf", "page": 1}},
                   {"title": "Hang the caliper", "text": "Never by the hose.", "tier": "general"}],
         "kit": {"tools": [{"name": "7 mm hex", "steps": [1]}],
                 "parts": [{"name": "Guide bolt", "qty": 2, "note": "replace", "page": {"file": "sample.pdf", "page": 1}}],
                 "torques": [{"fastener": "Guide bolt", "value": "30 Nm", "step": 1, "page": {"file": "sample.pdf", "page": 1}}],
                 "time": "30 min", "difficulty": "Easy", "before": ["Car on stands"], "after": ["Pump the pedal"]},
         "diagram": {"kind": "layout", "title": "Brake line", "nodes": [{"id": "mc", "label": "Master cylinder"},
                                                                     {"id": "cal", "label": "Caliper"}],
                     "edges": [{"from": "mc", "to": "cal", "label": "brake line"}]}}


class FormatBackend(LiveBackend):
    """Answers with scripted turns; a format request (fmt given) gets the step-card JSON."""

    def __init__(self, turns, cards=CARDS):
        super().__init__(turns)
        self.cards, self.formats = cards, 0

    def _stream(self, model, messages, tools, think, fmt, options, stop):
        if fmt:
            self.formats += 1
            yield Delta("content", json.dumps(self.cards) if self.cards is not None else "not json")
            yield DONE
            return
        yield from super()._stream(model, messages, tools, think, fmt, options, stop)


def _core(sample_home, md=JOB_MD, cards=CARDS, mode="auto"):
    backend = FormatBackend([[_read(), DONE], [Delta("content", md), DONE]], cards)
    core = app.Core(home=sample_home, model=app.ChatModel(backend, "m"))
    core.update_settings(lambda s: app.replace(s, chat_cards=mode))
    return core, backend


def test_job_answer_gets_cards_tiers_job_help_and_diagrams(sample_home):
    core, be = _core(sample_home)
    ans = list(core.ask("remove caliper", core.new_session(), structured=True))[-1]
    d = ans.data
    assert be.formats == 1 and d["kind"] == "howto" and d["markdown"] == JOB_MD
    assert [s["tier"] for s in d["steps"]] == ["manual", "general"]
    k = d["kit"]
    assert k["parts"][0]["qty"] == 2 and k["torques"][0]["value"] == "30 Nm" and k["torques"][0]["step"] == 1
    assert k["time"] == "30 min" and k["before"] == ["Car on stands"] and k["after"] == ["Pump the pedal"]
    flow = d["diagram"]["mermaid"]
    assert flow.startswith("flowchart TD") and "s1 --> s2" in flow and "class s1 man" in flow and "class s2 gen" in flow
    assert "click s1 call smolStep(0)" in flow
    assert d["diagram2"]["kind"] == "layout" and 'n1["Master cylinder"]' in d["diagram2"]["mermaid"]
    assert "n1 -->|brake line| n2" in d["diagram2"]["mermaid"]


def test_free_chat_stays_markdown(sample_home):
    md = "Do you mean the **front** or the rear caliper? (sample.pdf, p.1) covers the front."
    core, be = _core(sample_home, md=md)
    d = list(core.ask("caliper", core.new_session(), structured=True))[-1].data
    assert be.formats == 0 and d["kind"] == "text" and d["markdown"] == md
    assert d["sources"] == [{"file": "sample.pdf", "page": 1}] and d["unverified"] == []


@pytest.mark.parametrize("mode,formats", [("always", 1), ("ask", 0)])
def test_cards_setting(sample_home, mode, formats):
    core, be = _core(sample_home, md="Just one line (sample.pdf, p.1)." if mode == "always" else JOB_MD, mode=mode)
    d = list(core.ask("x", core.new_session(), structured=True))[-1].data
    assert be.formats == formats and (d["kind"] == "howto") == (mode == "always")


def test_format_pass_that_fails_keeps_the_markdown(sample_home):
    core, be = _core(sample_home, cards=None)
    d = list(core.ask("x", core.new_session(), structured=True))[-1].data
    assert be.formats == 1 and d["kind"] == "text" and d["markdown"] == JOB_MD


def test_v03_json_answers_still_work(sample_home):
    core, be = _core(sample_home, md=json.dumps(CARDS))
    d = list(core.ask("x", core.new_session(), structured=True))[-1].data
    assert be.formats == 0 and d["kind"] == "howto" and len(d["steps"]) == 2


def test_diagram_spec_validation():
    good = CARDS["diagram"]
    assert app.diagram_mermaid(good)
    assert app.diagram_mermaid({**good, "kind": "pie"}) == ""
    assert app.diagram_mermaid({**good, "edges": [{"from": "mc", "to": "nowhere"}]}) == ""
    assert app.diagram_mermaid({**good, "nodes": [{"id": f"n{i}", "label": "x"} for i in range(60)]}) == ""
    w = app.diagram_mermaid({**good, "kind": "wiring", "nodes": [{"id": "a", "label": 'Fuse "F12"'}, {"id": "b", "label": "Pump"}],
                             "edges": [{"from": "a", "to": "b"}]})
    assert "#quot;F12#quot;" in w and "n1 --- n2" in w
    diag = app.parse_answer(json.dumps({"kind": "diag", "title": "No start", "steps": [
        {"title": "Battery", "text": "Check", "level": "Most likely"}, {"title": "Starter", "text": "Check"}]}), {}, set())
    assert diag["diagram"]["mermaid"].startswith("flowchart LR") and "q --> s2" in diag["diagram"]["mermaid"]
    assert "diagram" not in app.parse_answer(json.dumps({"kind": "look", "title": "x", "steps": [{"title": "a", "text": "b"}]}), {}, set())


def test_want_cards():
    assert app.want_cards(JOB_MD, "auto") and not app.want_cards("One line.", "auto")
    assert app.want_cards("x", "always") and not app.want_cards(JOB_MD, "ask")


@pytest.fixture
def srv(tmp_path, monkeypatch, lib_with_sample):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path / "h"))
    backend = FormatBackend([[_read(), DONE], [Delta("content", JOB_MD), DONE]])
    core = app.Core(home=tmp_path / "h", model=app.ChatModel(backend, "m"))
    core.library = lib_with_sample
    core.update_settings(lambda s: app.replace(s, chat_cards="ask"))
    server = app.Server(core, app.ui_dir())
    base = server.start().split("/?")[0]
    h = {app.TOKEN_HEADER: server.token}

    def call(path, body):
        return requests.post(base + path, json=body, headers=h, timeout=30).json()

    cid = call("/api/ask", {"question": "remove caliper"})["chat"]
    r = requests.get(base + "/api/events", params={"chat": cid, "since": 0, "t": server.token}, stream=True, timeout=30)
    for line in r.iter_lines(decode_unicode=True):
        if line.startswith("data: ") and json.loads(line[6:])["kind"] == "done":
            break
    yield server, call, cid, backend
    server.stop()


def test_make_cards_on_request_then_job_sheets(srv):
    server, call, cid, be = srv
    assert server.chats.runs[cid].messages[1]["data"]["kind"] == "text"
    assert "error" in call("/api/chat/jobsheet", {"chat": cid, "index": 1, "format": "pdf", "no_dialog": True})
    r = call("/api/chat/cards", {"chat": cid, "index": 1})
    assert r["data"]["kind"] == "howto" and r["data"]["markdown"] == JOB_MD and be.formats == 1
    saved = json.loads((server.chats.dir / f"{cid}.json").read_text("utf-8"))["messages"][1]["data"]
    assert saved["kind"] == "howto" and not saved["steps"][0]["unverified"]
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="200" height="60"><rect x="5" y="5" width="80" height="40" '
           'fill="#fff4ec" stroke="#e8590c"/><text x="12" y="30">1. Undo</text></svg>')
    for fmt, magic in (("md", b"# Remove"), ("pdf", b"%PDF"), ("docx", b"PK")):
        out = call("/api/chat/jobsheet", {"chat": cid, "index": 1, "format": fmt, "no_dialog": True, "svgs": [svg]})
        data = open(out["path"], "rb").read()
        assert data.startswith(magic) and out["name"].endswith(f"_job-sheet.{fmt}")
        if fmt == "md":
            t = data.decode()
            assert "_Question: remove caliper_" in t and "1. [ ] **Undo the guide bolts** Undo both. — Manual (sample.pdf, p.1)" in t
            assert "— General practice" in t and "| Guide bolt | 30 Nm | 1 | sample.pdf p.1 |" in t
            assert "Time: 30 min (estimate)" in t and "```mermaid\nflowchart TD" in t and "- [ ] Pump the pedal" in t
        if fmt == "pdf":
            import pymupdf
            assert pymupdf.open(stream=data, filetype="pdf").page_count >= 2  # the diagram page
    assert "error" in call("/api/chat/cards", {"chat": cid, "index": 0})
    assert "error" in call("/api/chat/jobsheet", {"chat": cid, "index": 1, "format": "xlsx"})


def test_history_summary_past_70_percent(sample_home):
    core, be = _core(sample_home, md="Short answer (sample.pdf, p.1).")
    s = core.new_session()
    for q in ("one", "two", "three", "four"):
        be.n = 0
        list(core.ask(q, s, structured=True))
    s.ctx_used = int(core.settings.num_ctx * 0.8)
    be.turns = [[Delta("content", "Car: CC 2.0T. Asked about one and two."), DONE]]
    be.n = 0
    core._maybe_summarise(s, core._injected["thorough"] if core._injected.get("thorough") else app.ChatModel(be, "m"))
    for _ in range(50):
        if not s.summarising:
            break
        time.sleep(0.05)
    users = [m for m in s.messages if m["role"] == "user"]
    assert users[0]["content"].startswith("[Summary of the earlier conversation]") and "CC 2.0T" in users[0]["content"]
    assert [m["content"] for m in users[1:]] == ["two", "three", "four"]  # the last three stay word for word
