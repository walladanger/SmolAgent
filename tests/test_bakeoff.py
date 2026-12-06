"""Roadmap v0.4 Stage 2, task T2.2: the agent-loop bake-off runner and its scorecard."""
import json
import re
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
import requests

import app

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_bakeoff import FakeBakeoff  # noqa: E402

COLS = [k for k, _ in app.BAKEOFF_COLUMNS]


@pytest.fixture
def fake():
    f = FakeBakeoff()
    yield f
    f.close()


def _bk(fake, lib, **kw):
    kw.setdefault("loops", ["own", "strands"])
    kw.setdefault("local", ["think:8b"])
    kw.setdefault("step_questions", 1)
    kw.setdefault("static", False)
    kw.setdefault("checkset", [])
    kw.setdefault("keys", {"openai": "k-openai"}.get)
    kw.setdefault("cloud_urls", {"openai": fake.url})
    return app.Bakeoff(base=fake.url, library=lib, settings=replace(app.Settings(), num_ctx=4096), **kw)


def test_scorecard_has_every_column_for_two_loops(fake, lib_with_sample):
    b = _bk(fake, lib_with_sample, vision="vl:3b")
    r = b.run()
    assert not r["aborted"], r["error"]
    assert [x["loop"] for x in r["rows"]] == ["own", "strands"]
    for row in r["rows"]:
        assert set(COLS) <= set(row), set(COLS) - set(row)
        assert row["think_on"] == "yes" and row["think_off"] == "yes", row
        assert row["num_ctx_ok"] and row["num_ctx"].endswith(row["num_ctx"].split(" / ")[1])
        assert row["images"] == "yes", (row["label"], b.details[row["loop"]]["images"])
        assert row["steps"] == "100 % (1 / 1)", b.details[row["loop"]]["steps"]
        assert isinstance(row["ttft_s"], float) and isinstance(row["answer_s"], float)
        assert isinstance(row["stop_s"], float) and row["stop_s"] < 1.0, b.details[row["loop"]]["stop"]
        assert row["checkset"] == "waiting for T2.1" and row["r1"] == "skipped"
        assert not row["errors"], row["errors"]
    sent = [x for x in fake.chat_bodies() if x.get("model") == "think:8b"]
    assert {x.get("think") for x in sent} >= {True, False}
    assert all((x.get("options") or {}).get("num_ctx") == 4096 for x in sent)


def test_deselected_loops_are_skipped(fake, lib_with_sample):
    made = []

    def make(lid, model):
        made.append(lid)
        return app.build_agent(lib_with_sample, model, harness=lid)
    r = _bk(fake, lib_with_sample, loops=["strands-app"], make_loop=make).run()
    assert [x["loop"] for x in r["rows"]] == ["strands-app"]
    assert set(made) == {"strands-app"}
    assert app.Bakeoff(base=fake.url, library=lib_with_sample, settings=app.Settings(), loops=[],
                       local=["think:8b"]).plan()["problems"] == ["Tick at least one agent loop."]


def test_wire_tap_catches_a_loop_that_drops_the_think_switch(fake, lib_with_sample):
    class DropThink:
        def __init__(self, inner):
            self.inner = inner

        def run(self, model, *a, **kw):
            return self.inner.run(replace(model, think=None), *a, **kw)

    def make(lid, model):
        return DropThink(app.build_agent(lib_with_sample, model, harness=lid))
    r = _bk(fake, lib_with_sample, loops=["own"], make_loop=make).run()
    row = r["rows"][0]
    assert row["think_on"] == "NO" and row["think_off"] == "NO"
    assert "absent" in r["details"]["own"]["wire"]["runs"][0]["think_sent"]


def test_model_without_thinking_is_marked_not_failed(fake, lib_with_sample):
    row = _bk(fake, lib_with_sample, loops=["own"], local=["plain:8b"]).run()["rows"][0]
    assert row["think_on"] == row["think_off"] == "model can't think"
    assert row["images"].startswith("skipped")


def test_stop_during_a_run_stops_cleanly(fake, lib_with_sample):
    b = _bk(fake, lib_with_sample, loops=["own", "strands"], step_questions=5)
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", b.run()))
    t.start()
    for _ in range(200):
        if b.calls:
            break
        time.sleep(0.02)
    t0 = time.perf_counter()
    b.stop("Stopped by you.")
    t.join(15)
    assert not t.is_alive() and time.perf_counter() - t0 < 10
    r = out["r"]
    assert r["aborted"] and r["error"] == "Stopped by you." and b.progress["finished"]
    assert "strands" not in r["details"]  # never started
    with pytest.raises(requests.RequestException):  # the wire tap is closed
        requests.get(b.tap.url + "/api/version", timeout=1)


def test_checkset_is_scored_with_follow_ups(fake, lib_with_sample):
    cases = [{"id": "torque-1", "question": "Front caliper guide bolt torque?", "follow_ups": ["And the rear?"]}]
    seen = []

    def scorer(case, ans):
        seen.append((case["id"], ans["text"]))
        return {"pass": "sample.pdf" in ans["text"], "why": "cites the page"}
    b = _bk(fake, lib_with_sample, loops=["own"], checkset=cases, scorer=scorer)
    row = b.run()["rows"][0]
    assert row["checkset"] == "1 / 1" and seen[0][0] == "torque-1"
    follow = [x for x in fake.chat_bodies() if any("And the rear?" in str(m.get("content")) for m in x["messages"])]
    assert follow and any("Front caliper" in str(m.get("content")) for m in follow[0]["messages"])


def test_r1_two_local_and_two_cloud_at_once(fake, lib_with_sample):
    cloud = [app.PerfModel("gpt-a", "openai"), app.PerfModel("gpt-b", "openai")]
    b = _bk(fake, lib_with_sample, loops=["own"], local=["think:8b", "plain:8b"], cloud=cloud, cloud_ok=["openai"])
    assert b.plan()["problems"] == []
    r = b.run()
    r1 = r["details"]["own"]["r1"]
    assert r1["pass"], r1
    assert [m["member"] for m in r1["members"]] == ["think:8b", "plain:8b", "openai/gpt-a", "openai/gpt-b"]
    assert r["rows"][0]["r1"].startswith("pass")


def test_r1_needs_both_kinds_and_keys(fake, lib_with_sample):
    p = _bk(fake, lib_with_sample, cloud=[app.PerfModel("x", "openai")]).plan()
    assert any("isn't switched on" in x for x in p["problems"])
    p = _bk(fake, lib_with_sample, local=["think:8b"]).plan()
    assert any(n.startswith("R1 is skipped") for n in p["notes"])
    assert any("Check set: waiting for T2.1" in n for n in p["notes"])


def test_static_numbers():
    assert app.adapter_lines("own") > 100 and app.adapter_lines("strands") > 100
    assert app.extra_install_mb("own") == 0.0 and app.import_seconds("own") == 0.0
    mb = app.extra_install_mb("strands")
    assert mb is None or mb > 0


def test_report_saved_listed_and_printed(fake, lib_with_sample, tmp_path):
    r = _bk(fake, lib_with_sample, loops=["own"]).run()
    rid = app.save_perf_report(r, tmp_path)
    d = tmp_path / rid
    assert (d / "bakeoff.json").is_file() and (d / "bakeoff.html").is_file()
    assert app.perf_report_file(rid, tmp_path) == d / "bakeoff.html"
    html = (d / "bakeoff.html").read_text("utf-8")
    for _, name in app.BAKEOFF_COLUMNS[1:]:
        assert name in html
    runs = app.list_perf_runs(tmp_path)
    assert runs[0]["kind"] == "bakeoff" and runs[0]["loops"] == ["Own loop"]
    txt = app.bakeoff_table_text(json.loads((d / "bakeoff.json").read_text("utf-8")))
    row = r["rows"][0]
    assert f"{row['ttft_s']}" in txt and row["steps"] in txt and "Thinking on, on the wire" in txt


def test_cli_args():
    a = app.parse_args(["--bakeoff", "--loops", "own,strands", "--models", "qwen3:8b", "--vision-model", "vl:3b",
                        "--step-questions", "2"])
    assert a.bakeoff and a.loops == "own,strands" and a.vision_model == "vl:3b" and a.step_questions == 2
    assert app.parse_args(["--bakeoff"]).loops == "own,strands,strands-app"


def test_cli_runs_and_prints_the_scorecard(fake, sample_home, monkeypatch, capsys, tmp_path):
    core = app.Core(home=sample_home)
    monkeypatch.setattr(core, "_base_url", lambda: fake.url)
    try:
        args = app.parse_args(["--bakeoff", "--loops", "own", "--models", "think:8b", "--step-questions", "1"])
        assert app._bakeoff_cli(args, core, tmp_path / "perf") == 0
    finally:
        core.library.close()
    out = capsys.readouterr().out
    assert "Own loop" in out and "Scorecard:" in out
    assert re.search(r"Thinking on, on the wire +yes", out), out
    rid = app.list_perf_runs(tmp_path / "perf")[0]["id"]
    saved = json.loads((tmp_path / "perf" / rid / "bakeoff.json").read_text("utf-8"))
    assert re.search(rf"First token \(s, median\) +{saved['rows'][0]['ttft_s']}\n", out), out


@pytest.fixture
def server(sample_home):
    core = app.Core(home=sample_home)
    srv = app.Server(core, app.ui_dir())
    url = srv.start()
    yield srv, url.split("/?")[0], core
    srv.stop()
    core.library.close()


def test_bakeoff_endpoints(server, fake, monkeypatch):
    srv, base, core = server
    h = {app.TOKEN_HEADER: srv.token}
    monkeypatch.setattr(core, "_base_url", lambda: fake.url)
    plan = requests.post(base + "/api/perf/bakeoff/plan", headers=h, json={"loops": [], "models": []}, timeout=5).json()
    assert "Tick at least one agent loop." in plan["problems"]
    assert requests.post(base + "/api/perf/bakeoff", headers=h, json={"loops": ["own"]}, timeout=5).status_code == 400
    ok = requests.post(base + "/api/perf/bakeoff", headers=h,
                       json={"loops": ["own"], "models": ["think:8b"], "step_questions": 1}, timeout=5)
    assert ok.json() == {"ok": True}
    busy = requests.post(base + "/api/perf/run", headers=h, json={"tests": ["speed"], "models": ["m1"]}, timeout=5)
    assert busy.status_code == 400
    for _ in range(300):
        st = requests.get(base + "/api/perf/status", headers=h, timeout=5).json()
        if not st["running"]:
            break
        time.sleep(0.1)
    p = st["progress"]
    assert p["kind"] == "bakeoff" and p["report_id"] and not p["aborted"], p
    assert st["rows"][0]["think_on"] == "yes"
    page = requests.get(f"{base}/api/perf/report/{p['report_id']}?t={srv.token}", timeout=5)
    assert page.status_code == 200 and "Agent loop bake-off" in page.text
    runs = requests.get(base + "/api/perf/runs", headers=h, timeout=5).json()["runs"]
    assert runs[0]["kind"] == "bakeoff"
