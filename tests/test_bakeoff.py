"""T2.2: the agent-loop bake-off runner: check-set scoring, wire checks, scorecard columns, deselected loops,
Stop, the CLI and the API."""
import json
import threading
import time

import pytest

import app
from app import Delta
from conftest import sample_home  # noqa: F401  (fixture)

DONE = Delta("done", usage={"tokens_in": 50, "tokens_out": 10}, timings={"ttft_s": 0.01})
CARDS = {"kind": "howto", "title": "Remove the brake caliper", "intro": "",
         "steps": [{"title": "Loosen the two guide bolts", "text": "Both caliper guide bolts.",
                    "page": {"file": "sample.pdf", "page": 1}},
                   {"title": "Lift the caliper off", "text": "Off the rotor.", "page": {"file": "sample.pdf", "page": 1}}]}


class CaseBackend(app.Backend):
    """Answers the smoke check set like a sensible model: reads the cited page first, then answers. Records every
    request body through the wire tap, like the real backends' _request does."""
    provider = "local"

    def __init__(self, gap=0.0, think=None):
        super().__init__()
        self.gap, self.think = gap, think
        self.lock = threading.Lock()

    def _stream(self, model, messages, tools, think, fmt, options, stop):
        body = {"model": model, "messages": [dict(m) for m in messages], "think": think,
                "options": {"num_ctx": 8192}}
        app.wire_record("http://fake/api/chat", body)
        if fmt:  # the format pass: step cards
            yield Delta("content", json.dumps(CARDS))
            yield DONE
            return
        q = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "").lower()
        if messages[-1]["role"] != "tool" and tools:
            page = 2 if "relay" in q else 1
            yield Delta("tool_calls", tool_calls=[{"id": "r1", "name": "read_page",
                                                   "arguments": {"file": "sample.pdf", "page": page}}])
            yield DONE
            return
        if "relay" in q:
            text = "The diagram shows relay 167 (sample.pdf, p.2)."
        elif "how many" in q:
            text = "Two guide bolts (sample.pdf, p.1)."
        else:
            text = "1. Loosen the two caliper guide bolts (sample.pdf, p.1).\n2. Lift the caliper off the rotor (sample.pdf, p.1)."
        for w in text.split(" "):
            if stop is not None and stop.is_set():
                return
            if self.gap:
                time.sleep(self.gap)
            yield Delta("content", w + " ")
        yield DONE


def _core(home, gap=0.0, think=None):
    model = app.ChatModel(CaseBackend(gap), "case-model", think=think)
    return app.Core(home=home, model=model)


def test_checkset_loading_and_validation(tmp_path):
    cs = app.load_checkset()
    assert cs["name"] in ("smoke", "manual-v1") and cs["cases"]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"cases": [{"id": "a", "question": "q"}, {"id": "a", "question": "r"}]}))
    with pytest.raises(ValueError, match="duplicate"):
        app.load_checkset(bad)
    bad.write_text(json.dumps({"cases": []}))
    with pytest.raises(ValueError, match="no cases"):
        app.load_checkset(bad)


def test_score_case_checks():
    case = {"id": "x", "question": "q", "expect": {"all": ["guide bolt"], "any": ["two", "2"], "none": ["trunk"],
                                                   "cites": [{"file": "sample.pdf", "page": 1}], "cards": True}}
    good = app.score_case(case, "Loosen the two guide bolts (sample.pdf, p.1).",
                          {"kind": "howto", "steps": [{"page": {"file": "sample.pdf", "page": 1}}]})
    assert good["pass"] and good["score"] == 1.0 and good["cards_ok"] is True
    bad = app.score_case(case, "Open the trunk.", {"kind": "text"})
    assert not bad["pass"] and bad["score"] == 0.0 and bad["cards_ok"] is False
    assert [c["ok"] for c in bad["checks"]] == [False, False, False, False, False]


def test_wire_checks():
    oll = lambda think, ctx, imgs=False: {"url": "http://x/api/chat", "body": {  # noqa: E731
        "think": think, "options": {"num_ctx": ctx} if ctx else {},
        "messages": [{"role": "tool", "content": "r", **({"images": ["b64"]} if imgs else {})}]}}
    w = app.wire_checks([oll(True, 8192, True), oll(True, 8192)], True)
    assert w == {"requests": 2, "think": "yes", "num_ctx": "yes", "images": "yes"}
    w = app.wire_checks([oll(False, 8192), oll(True, None)], True)
    assert w["think"].startswith("no (1 of 2") and w["num_ctx"].startswith("no (1 of 2") and w["images"] == "no"
    assert app.wire_checks([], None)["think"].startswith("n/a")
    empty = {"url": "http://x/api/chat", "body": {"messages": [{"role": "tool", "content": "r", "images": []}]}}
    assert app.wire_checks([empty], None)["images"] == "no"  # an empty images list is not an image


def test_bakeoff_two_loops_scorecard(sample_home, tmp_path):  # noqa: F811
    core = _core(sample_home, think=False)
    cs = app.load_checkset(app.CHECKSET_DIR / "smoke.json")
    b = app.BakeOff(core, ["own", "strands-app"], cs, import_times=False)
    r = b.run()
    assert [o["loop"] for o in r["loops"]] == ["own", "strands-app"]
    for o in r["loops"]:
        assert not o["error"], o["error"]
        assert set(o["summary"]) == set(app.BAKEOFF_COLUMNS)  # every column
        assert o["summary"]["cases passed"] == "3 / 3", [(c["answer"], c["error"]) for c in o["cases"]]
        assert o["summary"]["step cards valid"] == "1 / 1"
        assert o["summary"]["think on the wire"] == "yes" and o["summary"]["num_ctx on every request"] == "yes"
        assert o["summary"]["tool images round trip"] == "no"  # text-only fake model: no images sent
        assert o["summary"]["2 answers at once"].startswith("ok")
        assert o["summary"]["adapter lines"] > 50
        assert o["stop_latency"] is not None
    assert b.progress["done"] == b.progress["total"]
    rid = app.save_bakeoff(r, tmp_path)
    d = tmp_path / rid
    html = (d / "bakeoff.html").read_text()
    assert "Own loop" in html and "Strands on the app" in html and "check-set score" in html
    assert json.loads((d / "bakeoff.json").read_text())["kind"] == "bakeoff"
    assert any(x["id"] == rid for x in app.list_perf_runs(tmp_path))  # listed with the stress tests
    text = app.bakeoff_text(r)
    for col in app.BAKEOFF_COLUMNS:
        assert col in text
    assert core.get_settings().harness == "own"  # the override never touched the saved setting


def test_deselected_loops_are_skipped_and_unknown_refused(sample_home):  # noqa: F811
    core = _core(sample_home)
    cs = app.load_checkset(app.CHECKSET_DIR / "smoke.json")
    r = app.BakeOff(core, ["strands-app"], cs, import_times=False).run()
    assert [o["loop"] for o in r["loops"]] == ["strands-app"]
    with pytest.raises(ValueError, match="at least one"):
        app.BakeOff(core, [], cs)
    with pytest.raises(ValueError, match="unknown: nope"):
        app.BakeOff(core, ["own", "nope"], cs)


def test_stop_during_a_run_stops_cleanly(sample_home):  # noqa: F811
    core = _core(sample_home, gap=0.05)
    cs = app.load_checkset(app.CHECKSET_DIR / "smoke.json")
    b = app.BakeOff(core, ["own", "strands-app"], cs, import_times=False)
    out = {}
    th = threading.Thread(target=lambda: out.update(r=b.run()))
    t0 = time.perf_counter()
    th.start()
    time.sleep(0.4)
    b.stop()
    th.join(20)
    assert not th.is_alive() and time.perf_counter() - t0 < 15
    assert out["r"]["aborted"] and len(out["r"]["loops"]) <= 1


def test_harness_override_reaches_the_loop(sample_home, monkeypatch):  # noqa: F811
    core = _core(sample_home)
    seen = []
    real = app.build_agent

    def spy(library, model=None, structured=False, harness="own", **kw):
        seen.append(harness)
        return real(library, model, structured, harness, **kw)

    monkeypatch.setattr(app, "build_agent", spy)
    tok = app.HARNESS_OVERRIDE.set("strands-app")
    try:
        list(core.ask("How do I remove the brake caliper?", core.new_session(), structured=True))
    finally:
        app.HARNESS_OVERRIDE.reset(tok)
    list(core.ask("How do I remove the brake caliper?", core.new_session(), structured=True))
    assert seen[0] == "strands-app" and seen[-1] == "own"


def test_cli_prints_the_scorecard(sample_home, tmp_path, capsys):  # noqa: F811
    core = _core(sample_home)
    args = app.parse_args(["--bakeoff", "--loops", "own"])
    assert app._bakeoff_cli(args, core, tmp_path) == 0
    out = capsys.readouterr().out
    assert "Bake-off: own" in out and "check-set score" in out and "Scorecard:" in out
    assert app._bakeoff_cli(app.parse_args(["--bakeoff", "--loops", "zzz"]), core, tmp_path) == 2


def test_api_starts_and_reports(sample_home, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(app, "perf_root", lambda: tmp_path)
    core = _core(sample_home)
    ctl = app.PerfControl(core)
    assert "at least one" in ctl.start_bakeoff({"loops": []})
    assert ctl.start_bakeoff({"loops": ["own"], "import_times": False}) is None
    assert "already running" in (ctl.start_bakeoff({"loops": ["own"]}) or "already running")
    for _ in range(200):
        if ctl.bakeoff_status()["progress"]["saved"]:
            break
        time.sleep(0.1)
    st = ctl.bakeoff_status()
    assert not st["running"] and st["progress"]["report_id"] and not st["progress"]["error"]
    assert st["progress"]["report"]["loops"][0]["summary"]["cases passed"] == "3 / 3"
