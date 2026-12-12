"""Roadmap v0.4 Stage 0: performance meter and stress test."""
import json
import sys
import time
from pathlib import Path

import pytest
import requests

import app

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_perf import FakePerf  # noqa: E402

KEYS = {"openai": "k-openai", "anthropic": "k-anthropic", "gemini": "k-gemini"}
NVSMI = ("0, GPU-aaa, NVIDIA GeForce Compute GPU, 18000, 24576, 97, 71, 305.20, 310.00, 1695, 2100\n"
         "1, GPU-bbb, NVIDIA GeForce Compute GPU, 512, 24576, 0, 40, [N/A], 310.00, 210, 2100\n")


@pytest.fixture
def fake():
    f = FakePerf(delay=0.05)
    yield f
    f.close()


def _cool():
    return [{"index": 0, "name": "compute GPU", "temp": 50.0, "sm_mhz": 1700.0, "used_mb": 1000.0}]


def _test(fake, models, tests, **kw):
    kw.setdefault("keys", KEYS.get)
    kw.setdefault("cloud_urls", {p: fake.url for p in KEYS})
    kw.setdefault("gpus", _cool)
    kw.setdefault("sample_every", 0.05)
    return app.StressTest(base=fake.url, models=[app.PerfModel.parse(m) for m in models], tests=tests, **kw)


# ---- meter ----

def test_parse_perf_gpus():
    rows = app.parse_perf_gpus(NVSMI)
    assert [r["index"] for r in rows] == [0, 1]
    assert rows[0]["used_mb"] == 18000 and rows[0]["util"] == 97 and rows[0]["temp"] == 71
    assert rows[0]["power_w"] == pytest.approx(305.2) and rows[0]["sm_max_mhz"] == 2100
    assert rows[1]["power_w"] is None  # [N/A]


def test_cpu_ram_sample():
    m = app.CpuRam()
    m.sample()
    time.sleep(0.05)
    s = m.sample()
    assert set(s) == {"cpu_pct", "ram_used_mb", "ram_total_mb"}
    if sys.platform.startswith("linux"):
        assert s["ram_total_mb"] > 0 and 0 <= s["cpu_pct"] <= 100


# ---- workloads ----

def test_synthetic_text_deterministic_and_sized():
    a, b = app.synthetic_text(4096), app.synthetic_text(4096)
    assert a == b and a != app.synthetic_text(4096, seed=7)
    words = len(a.split())
    assert 0.7 * 4096 / 1.3 <= words <= 1.3 * 4096 / 1.3


def test_workloads_have_fixed_ids():
    assert app.PERF_WORKLOAD_IDS == ("short", "long_4k", "long_16k", "long_32k", "gen_1024", "think_on",
                                     "think_off", "structured")
    assert app.perf_prompt(app.perf_workload("long_4k")) == app.perf_prompt(app.perf_workload("long_4k"))


# ---- raw calls ----

def test_local_call_reads_engine_counters(fake):
    c = app.perf_call_local(fake.url, "m1", app.perf_workload("short"), 8192)
    assert c.ok and c.ttft_s is not None and c.ttft_s < c.total_s
    assert c.gen_tokens == 256 and c.gen_tps == pytest.approx(256 / 0.05, rel=0.01)
    assert c.prompt_tps and c.load_s == pytest.approx(0.1)
    body = fake.chat_bodies()[-1]
    assert body["options"] == {"temperature": 0, "seed": app.PERF_SEED, "num_predict": 256, "num_ctx": 8192}
    assert body["keep_alive"] == -1 and body["stream"] is True


def test_local_call_retries_without_think():
    f = FakePerf(no_think=("plain",))
    try:
        c = app.perf_call_local(f.url, "plain", app.perf_workload("think_on"), 8192)
        assert c.ok and c.think is None
        assert "think" in f.chat_bodies()[0] and "think" not in f.chat_bodies()[1]
    finally:
        f.close()


def test_structured_answer_is_checked(fake):
    c = app.perf_call_local(fake.url, "m1", app.perf_workload("structured"), 8192)
    assert c.json_ok is True
    assert fake.chat_bodies()[-1]["format"] == app.PERF_STEPS_SCHEMA


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_cloud_calls_parse_streams(fake, provider):
    c = app.perf_call_cloud(provider, "m", app.perf_workload("short"), KEYS[provider], base=fake.url)
    assert c.ok, c.error
    assert c.ttft_s is not None and c.gen_tokens == 256 and c.gen_tps and c.prompt_tokens in (40, 41, 42)


def test_cloud_bad_key_is_an_error(fake):
    c = app.perf_call_cloud("openai", "m", app.perf_workload("short"), "wrong", base=fake.url)
    assert not c.ok and "bad key" in c.error


def test_cold_load(fake):
    r = app.perf_cold_load(fake.url, "m1", 8192)
    assert r["ok"] and r["load_s"] == 2.5 and r["vram_gb"] == 4.0
    gens = [b for p, b, _ in fake.requests if p == "/api/generate"]
    assert gens[0]["keep_alive"] == 0 and gens[1]["keep_alive"] == -1


# ---- runs ----

def test_speed_skips_workloads_bigger_than_context(fake):
    t = _test(fake, ["m1"], ["speed"], num_ctx=8192)
    rep = t.run()
    names = {r["workload"] for r in rep["results"]["speed"]["rows"]}
    assert "long_4k" in names and "long_16k" not in names and "long_32k" not in names
    assert rep["summary"][0]["gen_tps"] and not rep["aborted"]


def test_ramp_runs_models_concurrently(fake):
    fake.delay = 0.4
    t = _test(fake, ["m1", "m2"], ["ramp"], workloads=["short"], ramp_parallel=(1, 2))
    rep = t.run()
    two = rep["results"]["ramp"]["steps"][1]
    assert two["models"] == 2 and two["errors"] == 0 and two["wall_s"] < 0.75  # together, not 0.8 s in turn
    par = [p for p in rep["results"]["ramp"]["parallel"] if p["label"] == "m1"]
    assert [p["parallel"] for p in par] == [1, 2] and par[1]["aggregate_tps"] > 0


def test_r1_check_passes_when_local_models_run_together(fake):
    fake.delay = 0.3
    t = _test(fake, ["m1", "m2", "openai/gpt-x", "gemini/gem-x"], ["ramp"], cloud_ok=["openai", "gemini"],
              ramp_parallel=(1,))
    r1 = t.run()["results"]["ramp"]["r1"]
    assert r1["pass"], r1["why"]


def test_r1_check_fails_when_local_models_take_turns():
    f = FakePerf(delay=0.3, serial=True)
    try:
        t = _test(f, ["m1", "m2", "openai/gpt-x", "anthropic/claude-x"], ["ramp"],
                  cloud_ok=["openai", "anthropic"], ramp_parallel=(1,))
        r1 = t.run()["results"]["ramp"]["r1"]
        assert not r1["pass"] and "took turns" in r1["why"]
    finally:
        f.close()


def test_temperature_abort(fake):
    hot = lambda: [{"index": 1, "name": "compute GPU", "temp": 91.0, "sm_mhz": 1700.0, "used_mb": 1.0}]  # noqa: E731
    fake.delay = 0.3
    t = _test(fake, ["m1"], ["speed", "soak"], gpus=hot, minutes=1)
    rep = t.run()
    assert rep["aborted"] and "91 °C" in rep["error"] and "limit is 85 °C" in rep["error"]
    assert "soak" not in rep["results"]


def test_cloud_cap_refuses_before_start(fake):
    t = _test(fake, ["openai/gpt-x"], ["speed", "soak"], cloud_ok=["openai"], cloud_cap=1000, minutes=10)
    plan = t.plan()
    assert plan["cloud_tokens"] > 1000 and any("cap is 1,000" in p for p in plan["problems"])
    rep = t.run()
    assert rep["aborted"] and not fake.requests


def test_cloud_needs_opt_in_and_key(fake):
    assert any("isn't switched on" in p for p in _test(fake, ["openai/x"], ["speed"]).plan()["problems"])
    t = _test(fake, ["openai/x"], ["speed"], cloud_ok=["openai"], keys=lambda p: None)
    assert any("No OpenAI API key" in p for p in t.plan()["problems"])


def test_stop_mid_run(fake):
    fake.delay = 0.5
    t = _test(fake, ["m1"], ["speed"])
    import threading

    th = threading.Thread(target=t.run)
    th.start()
    time.sleep(0.3)
    t.stop("Stopped by you.")
    th.join(5)
    assert not th.is_alive() and t.progress["aborted"] and t.progress["error"] == "Stopped by you."


def test_context_stress_grows_until_limit(fake):
    t = _test(fake, ["m1"], ["context"], num_ctx=4096)
    turns = t.run()["results"]["context"]["models"][0]["turns"]
    assert len(turns) >= 2 and turns[-1]["prompt_tokens"] >= 4096 * 0.9
    assert turns[1]["prompt_tokens"] > turns[0]["prompt_tokens"]


def test_soak_reports_throttle_and_creep(fake):
    seq = iter(range(10_000))

    def gpus():
        i = next(seq)
        return [{"index": 0, "name": "compute GPU", "temp": 60.0, "sm_mhz": 1800.0 if i < 30 else 1400.0,
                 "used_mb": 1000.0 + i}]

    t = _test(fake, ["m1"], ["soak"], gpus=gpus, minutes=0.05, workloads=["short"])
    soak = t.run()["results"]["soak"]
    assert soak["requests"]["m1"] > 0 and soak["errors"]["m1"] == 0
    g = soak["gpus"][0]
    assert g["throttled"] is True and g["vram_creep_mb"] > 0


def test_internals_with_library(fake, lib_with_sample):
    t = _test(fake, [], ["internals"], library=lib_with_sample)
    res = t.run()["results"]["internals"]
    assert res["ingest_pages_per_s"] > 0 and res["first_search_ms"] >= 0 and res["search_ms_median"] >= 0
    assert res["render_ms_median"] >= 0 and res["figure_ms_median"] >= 0
    assert res["ingest_owner_pages_per_s"] > 0 and res["embed_chunks_per_s"] > 0
    ar = res["agent_run"]
    assert set(ar["tools_ms"]) >= {"search", "read_page"} and ar["loop_overhead_ms"] >= 0


def test_app_answer_through_the_agent(fake, lib_with_sample):
    t = _test(fake, ["m1"], ["speed"], workloads=["short"], library=lib_with_sample, settings=app.Settings())
    app_rows = t.run()["results"]["speed"]["app"]
    assert len(app_rows) == 1 and app_rows[0]["ok"], app_rows
    assert app_rows[0]["json_ok"] is True and app_rows[0]["answer_steps"] == 1 and app_rows[0]["agent_steps"] >= 1


def test_run_unloads_models_it_loaded(fake):
    fake.loaded["already"] = 1
    _test(fake, ["m1", "already"], ["cold_load"]).run()
    assert "already" in fake.loaded and "m1" not in fake.loaded


# ---- report ----

def test_report_html_and_runs_list(fake, tmp_path):
    rep = _test(fake, ["m1"], ["cold_load", "speed"], workloads=["short", "structured"]).run()
    rid = app.save_perf_report(rep, tmp_path)
    html = (tmp_path / rid / "report.html").read_text("utf-8")
    assert "SmolAgent performance report" in html and "m1" in html and "Cold load" in html
    assert "Structured answer" in html
    runs = app.list_perf_runs(tmp_path)
    assert runs[0]["id"] == rid and runs[0]["models"] == ["m1"]
    assert json.loads((tmp_path / rid / "report.json").read_text("utf-8"))["format"] == "smolagent-perf"


def test_model_spec_parse():
    assert app.PerfModel.parse("qwen3:8b") == app.PerfModel("qwen3:8b", "local")
    assert app.PerfModel.parse("openai/gpt-5-mini") == app.PerfModel("gpt-5-mini", "openai")
    assert app.PerfModel.parse("hf.co/unsloth/x:Q8_0").provider == "local"


# ---- server ----

@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path))
    core = app.Core(home=tmp_path)
    srv = app.Server(core, app.ui_dir())
    url = srv.start()
    yield srv, url.split("/?")[0], core
    srv.stop()
    core.library.close()


def test_perf_endpoints(server, fake, monkeypatch):
    srv, base, core = server
    h = {app.TOKEN_HEADER: srv.token}
    monkeypatch.setattr(core, "_base_url", lambda: fake.url)
    monkeypatch.setattr(app, "perf_gpus", lambda run=None: _cool())
    srv.perf.meter.gpus = _cool
    live = requests.get(base + "/api/perf/live", headers=h, timeout=5).json()
    assert live["running"] is False and isinstance(live["meter"], list)
    plan = requests.post(base + "/api/perf/plan", headers=h, json={"tests": ["speed"], "models": []},
                         timeout=5).json()
    assert plan["problems"] == ["Pick at least one model."]
    bad = requests.post(base + "/api/perf/run", headers=h, json={"tests": ["speed"], "models": []}, timeout=5)
    assert bad.status_code == 400
    ok = requests.post(base + "/api/perf/run", headers=h, json={"tests": ["speed"], "models": ["m1"],
                                                                "workloads": ["short"]}, timeout=5)
    assert ok.json() == {"ok": True}
    for _ in range(100):
        st = requests.get(base + "/api/perf/status", headers=h, timeout=5).json()
        if not st["running"]:
            break
        time.sleep(0.1)
    rid = st["progress"]["report_id"]
    assert rid and not st["progress"]["aborted"]
    runs = requests.get(base + "/api/perf/runs", headers=h, timeout=5).json()["runs"]
    assert runs[0]["id"] == rid
    page = requests.get(f"{base}/api/perf/report/{rid}?t={srv.token}", timeout=5)
    assert page.status_code == 200 and "SmolAgent performance report" in page.text
    assert requests.get(f"{base}/api/perf/report/..%2F..?t={srv.token}", timeout=5).status_code == 404
    assert requests.post(base + "/api/perf/stop", headers=h, json={}, timeout=5).json() == {"ok": True}
    opened = requests.post(base + "/api/perf/open", headers=h, json={"id": rid}, timeout=5).json()
    assert opened["opened"] is False and opened["url"].endswith(f"/api/perf/report/{rid}?t={srv.token}")
    assert requests.post(base + "/api/perf/open", headers=h, json={"id": "../x"}, timeout=5).status_code == 404


def test_cli_args():
    a = app.parse_args(["--stress", "--tests", "speed,ramp", "--models", "qwen3:8b,openai/gpt-5-mini",
                        "--cloud", "openai", "--minutes", "2"])
    assert a.stress and a.tests == "speed,ramp" and a.minutes == 2.0 and a.cloud == "openai"


def test_cli_runs_and_writes_report(fake, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path))
    core = app.Core(home=tmp_path)
    monkeypatch.setattr(core, "_base_url", lambda: fake.url)
    monkeypatch.setattr(app, "perf_gpus", lambda run=None: _cool())
    try:
        args = app.parse_args(["--stress", "--tests", "speed", "--models", "m1", "--workloads", "short"])
        assert app._stress_cli(args, core, tmp_path / "perf") == 0
    finally:
        core.library.close()
    out = capsys.readouterr().out
    assert "Report:" in out and (tmp_path / "perf").is_dir()
