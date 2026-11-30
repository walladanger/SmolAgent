import json
import threading

import pytest

import app
from app import Core, Event, EngineError, NO_TOOLS_WARNING, Status, render_page
from conftest import CITES_P1_P2, FAKE_OLLAMA, RaisingModel, ScriptedModel  # noqa: F401


def test_render_page_cached(core_with_sample):
    p1 = render_page(core_with_sample.library, "sample.pdf", 2)
    m = p1.stat().st_mtime_ns
    assert render_page(core_with_sample.library, "sample.pdf", 2) == p1 and p1.stat().st_mtime_ns == m
    assert p1.parent == app.data_dir() / "page_cache" and p1.read_bytes()[:4] == b"\x89PNG"


def test_ask_yields_steps_then_answer_with_pages(core_with_sample):
    evs = list(core_with_sample.ask("caliper?", core_with_sample.new_session()))
    assert evs[-1].kind == "answer" and any(e.kind == "step" for e in evs)
    assert 'searched "remove caliper"' in [e.text for e in evs if e.kind == "step"]
    assert [(f, p) for f, p, _ in evs[-1].pages] == [("sample.pdf", 2), ("sample.pdf", 1)]
    assert all(path.exists() for _, _, path in evs[-1].pages)


def test_ask_empty_library(tmp_home):
    core = Core(model=ScriptedModel())
    evs = list(core.ask("x", core.new_session()))
    assert evs == [Event("error", "No manuals indexed yet. Add your PDF folder in the Library tab.")]


def test_ask_model_failure_is_clean_error(sample_home):
    core = Core(home=sample_home, model=RaisingModel(ConnectionError("refused")))
    e = list(core.ask("x", core.new_session()))[-1]
    assert e.kind == "error" and "Test connection" in e.text and "Traceback" not in e.text
    assert "refused" in e.text and "\n" not in e.text


def test_ask_engine_not_running_never_builds_model(sample_home, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("build_model must not be called")
    monkeypatch.setattr(app, "build_model", boom)
    core = Core(home=sample_home)  # provider engine, nothing installed or running
    evs = list(core.ask("x", core.new_session()))
    assert evs == [Event("error", core.status().text)]
    assert evs[0].text == "Engine isn't installed. Click Install engine in Settings."


def test_status_engine_not_installed(tmp_home):
    assert Core(model=ScriptedModel()).status().text == "Engine isn't installed. Click Install engine in Settings."


def test_status_external_unreachable(tmp_home):
    core = Core(model=ScriptedModel())
    s = core.get_settings()
    s.provider, s.ollama_url = "ollama", "http://127.0.0.1:9"
    core.set_settings(s)
    assert core.status().text.startswith("Can't reach Ollama at http://127.0.0.1:9")
    assert json.loads((app.data_dir() / "config.json").read_text())["provider"] == "ollama"


def _ext(core, url, thorough, quick):
    s = core.get_settings()
    s.provider, s.ollama_url = "ollama", url
    s.thorough_model, s.quick_model = thorough, quick
    core.set_settings(s)
    return s


def test_status_external_ok_no_model_and_no_tools(tmp_home, fake_ollama_url):
    core = Core(model=ScriptedModel())
    _ext(core, fake_ollama_url, "missing:1b", "missing:1b")
    assert core.status() == Status(False, "Not installed: missing:1b. Click Pull role models.")
    for name in ("good:1b", "notools:1b"):
        list(core.models().pull(name))
    _ext(core, fake_ollama_url, "notools:1b", "good:1b")
    assert core.status() == Status(False, f"notools:1b: {NO_TOOLS_WARNING}")
    _ext(core, fake_ollama_url, "good:1b", "good:1b")
    assert core.status() == Status(True, "Ollama · Thorough good:1b · Quick good:1b")


def test_status_cloud_role_without_key(tmp_home, monkeypatch):
    monkeypatch.setattr(app.keyring, "get_password", lambda *a: None)
    core = Core(model=ScriptedModel())
    s = core.get_settings()
    s.thorough_provider, s.thorough_model = "openai", "gpt-x"
    s.quick_provider, s.quick_model = "openai", "gpt-x"
    core.set_settings(s)
    assert core.status() == Status(False, "Add your OpenAI API key in Settings.")
    monkeypatch.setattr(app.keyring, "get_password", lambda *a: "k")
    assert core.status() == Status(True, "Cloud · Thorough OpenAI gpt-x · Quick OpenAI gpt-x")
    with pytest.raises(EngineError):
        core.models()  # cloud-only roles: no local backend to manage models on


def test_models_engine_not_running_raises(tmp_home):
    with pytest.raises(EngineError, match="isn't installed"):
        Core(model=ScriptedModel()).models()


def test_install_progress_shows_in_status(tmp_home, monkeypatch):
    core = Core(model=ScriptedModel())
    gate, resume = threading.Event(), threading.Event()

    def fake_install(version=app.ENGINE_PINNED, progress=None, phase=None):
        progress("engine", 25, 100)
        gate.set()
        resume.wait(5)
        raise EngineError("x")
    monkeypatch.setattr(core.engine, "install", fake_install)
    t = threading.Thread(target=_safe, args=(core,))
    t.start()
    assert gate.wait(5)
    assert core.status().text == "Downloading the engine… (25%)"
    resume.set()
    t.join(5)
    assert core.status().text == "Engine isn't installed. Click Install engine in Settings."


def _safe(core):
    try:
        core.install_engine()
    except EngineError:
        pass


def test_update_engine_noop_when_current(tmp_home, monkeypatch):
    core = Core(model=ScriptedModel())
    monkeypatch.setattr(core.engine, "latest_version", lambda: "v1.2.0")
    monkeypatch.setattr(core.engine, "installed_version", lambda: "v1.2.0")
    monkeypatch.setattr(core.engine, "install", lambda *a, **k: pytest.fail("no install"))
    assert core.update_engine() == "v1.2.0"


def test_update_engine_installs_and_restarts(tmp_home, monkeypatch):
    core = Core(model=ScriptedModel())
    calls = []
    monkeypatch.setattr(core.engine, "latest_version", lambda: "v1.10.0")
    monkeypatch.setattr(core.engine, "installed_version", lambda: "v1.9.0")
    monkeypatch.setattr(core.engine, "stop", lambda: calls.append("stop"))
    monkeypatch.setattr(core.engine, "install", lambda v, progress=None, phase=None: calls.append(("install", v)) or v)
    monkeypatch.setattr(core.engine, "start", lambda *a, **k: calls.append("start") or "http://x")
    assert core.update_engine() == "v1.10.0"
    assert calls == ["stop", ("install", "v1.10.0"), "start"]


def test_set_settings_restarts_engine_on_port_change(tmp_home, monkeypatch):
    core = Core(model=ScriptedModel())
    calls = []
    monkeypatch.setattr(core.engine, "running", lambda: True)
    monkeypatch.setattr(core.engine, "stop", lambda: calls.append("stop"))
    monkeypatch.setattr(core.engine, "start", lambda *a, **k: calls.append("start") or "http://x")
    s = core.get_settings()
    s.theme = "Dark"
    core.set_settings(s)
    assert calls == []
    s.engine_port = 11440
    core.set_settings(s)
    assert calls == ["stop", "start"] and core.engine.settings.engine_port == 11440


def test_injected_model_survives_set_settings(sample_home):
    m = ScriptedModel(answer="(sample.pdf, p.1)")
    core = Core(home=sample_home, model=m)
    core.set_settings(core.get_settings())
    sess = core.new_session()
    assert list(core.ask("x", sess))[-1].kind == "answer" and sess.model is m


def test_library_stats_and_index_folder(tmp_home, tmp_path, text_pdf):
    import shutil
    core = Core(model=ScriptedModel())
    folder = tmp_path / "in"
    folder.mkdir()
    shutil.copy(text_pdf, folder / "a.pdf")
    rep = core.index_folder(str(folder))
    assert rep.added == ["a.pdf"] and core.library_stats()["files"] == 1


def test_shutdown_twice_is_safe(tmp_home):
    core = Core(model=ScriptedModel())
    core.shutdown()
    core.shutdown()


def _engine_core(sample_home, monkeypatch, urls):
    """Core on provider engine with a fake engine whose url comes from `urls[0]`; build_model captured."""
    core = Core(home=sample_home)
    core.settings.thorough_model = core.settings.quick_model = "qwen3:8b"
    built = []
    state = {"on": True}
    monkeypatch.setattr(core.engine, "installed_version", lambda: "v1")
    monkeypatch.setattr(core.engine, "running", lambda: state["on"])
    monkeypatch.setattr(core, "status", lambda: Status(True, "ok") if state["on"] else Status(False, ENGINE_DOWN))
    monkeypatch.setattr(core, "_installed_names", lambda base, timeout=2: {core.settings.thorough_model})
    monkeypatch.setattr(core, "_capabilities", lambda base, model, timeout=2: ["completion", "tools"])
    monkeypatch.setattr(app.RoleSlots, "ensure", lambda self, want, *a, **k: app.Ensure(want, None, False))

    def fake_build(s, role_name, engine_url=None, can_think=True):
        built.append(engine_url)
        return ScriptedModel(answer=CITES)
    monkeypatch.setattr(app, "build_model", fake_build)
    core.engine.url = urls[0]
    return core, built, state


ENGINE_DOWN = "Engine isn't running. Click Start engine in Settings."
CITES = "Loosen (sample.pdf, p.1)."


def test_engine_stops_between_asks_gives_status_error(sample_home, monkeypatch):
    core, built, state = _engine_core(sample_home, monkeypatch, ["http://127.0.0.1:11435"])
    sess = core.new_session()
    assert list(core.ask("a", sess))[-1].kind == "answer"
    state["on"] = False
    assert list(core.ask("b", sess)) == [Event("error", ENGINE_DOWN)]
    assert built == ["http://127.0.0.1:11435"]


def test_engine_restart_on_new_port_rebuilds_model_and_keeps_memory(sample_home, monkeypatch):
    core, built, state = _engine_core(sample_home, monkeypatch, ["http://127.0.0.1:11435"])
    sess = core.new_session()
    list(core.ask("a", sess))
    agent, steps = sess.agent, len(sess.agent.memory.steps)
    core.engine.url = "http://127.0.0.1:11437"
    assert list(core.ask("b", sess))[-1].kind == "answer"
    assert built == ["http://127.0.0.1:11435", "http://127.0.0.1:11437"]
    assert sess.agent is agent and agent.model is core._role_models['thorough'][1] and len(agent.memory.steps) > steps


def test_build_model_exception_is_standard_error(sample_home, monkeypatch):
    core, _, _ = _engine_core(sample_home, monkeypatch, ["http://127.0.0.1:11435"])

    def boom(*a, **k):
        raise ImportError("no litellm")
    monkeypatch.setattr(app, "build_model", boom)
    evs = list(core.ask("x", core.new_session()))
    assert len(evs) == 1 and evs[0].kind == "error"
    assert evs[0].text == ("Couldn't get an answer from the model: no litellm. "
                           "Check Settings → Test connection.")


# ---- final fix wave: C2 (single-flight engine jobs) ----
def _pinned_release(core, release_server, monkeypatch):
    monkeypatch.setattr(app, "ENGINE_PINNED", "v9.9.9")
    monkeypatch.setattr(app, "has_amd_gpu", lambda: False)
    core.engine.base_url = release_server.url


def test_concurrent_install_engine_downloads_once(tmp_home, release_server, monkeypatch):
    core = Core(model=ScriptedModel())
    _pinned_release(core, release_server, monkeypatch)
    release_server.delay = 0.3
    results = []

    def go():
        try:
            results.append(core.install_engine())
        except EngineError as e:
            results.append(e)

    ts = [threading.Thread(target=go) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert release_server.asset_gets() == 1
    assert "v9.9.9" in results
    busy = [r for r in results if isinstance(r, EngineError)]
    assert [str(b) for b in busy] == ["Engine is already installing."]
    assert core.engine.installed_version() == "v9.9.9"


def test_install_engine_noop_when_installed(tmp_home, release_server, monkeypatch):
    core = Core(model=ScriptedModel())
    _pinned_release(core, release_server, monkeypatch)
    core.install_engine()
    n = len(release_server.requests)
    monkeypatch.setattr(core.engine, "install", lambda *a, **k: pytest.fail("must not reinstall"))
    assert core.install_engine() == "v9.9.9" and len(release_server.requests) == n


def test_engine_jobs_are_single_flight(tmp_home, monkeypatch):
    core = Core(model=ScriptedModel())
    gate, release = threading.Event(), threading.Event()

    def slow_install(version, progress=None, phase=None):
        gate.set()
        release.wait(10)
        return version
    monkeypatch.setattr(core.engine, "install", slow_install)
    t = threading.Thread(target=core.install_engine)
    t.start()
    try:
        assert gate.wait(5)
        assert core.engine_job() == "installing"
        for op in (core.start_engine, core.update_engine, core.install_engine):
            with pytest.raises(EngineError, match=r"^Engine is already installing\.$"):
                op()
    finally:
        release.set()
        t.join(10)
    assert core.engine_job() is None


def test_update_engine_restarts_old_engine_when_install_fails(tmp_home, monkeypatch):
    core = Core(model=ScriptedModel())
    calls = []
    state = {"on": True}
    monkeypatch.setattr(core.engine, "latest_version", lambda: "v1.10.0")
    monkeypatch.setattr(core.engine, "installed_version", lambda: "v1.9.0")
    monkeypatch.setattr(core.engine, "running", lambda: state["on"])
    monkeypatch.setattr(core.engine, "stop", lambda: calls.append("stop") or state.update(on=False))

    def bad_install(v, progress=None, phase=None):
        calls.append("install")
        raise EngineError("offline")
    monkeypatch.setattr(core.engine, "install", bad_install)
    monkeypatch.setattr(core.engine, "start", lambda *a, **k: calls.append("start") or "http://x")
    with pytest.raises(EngineError, match="offline"):
        core.update_engine()
    assert calls == ["stop", "install", "start"]


def test_status_shows_install_phases(tmp_home, release_server, monkeypatch):
    core = Core(model=ScriptedModel())
    _pinned_release(core, release_server, monkeypatch)
    banners = []
    core.install_engine(phase=lambda text: banners.append(core.status().text))
    assert banners == ["Verifying the engine…", "Unpacking the engine…"]
    assert core.status().text == "Engine isn't running. Click Start engine in Settings."


def _fake_gpus(*names):
    return [app.GpuInfo(f"GPU-{n}", f"Card {n}", 24576, "4", "8", False) for n in names]


def test_core_applies_gpus_and_default_roles(tmp_home, monkeypatch):
    found = {"gpus": _fake_gpus("aaa", "bbb")}
    core = Core(model=ScriptedModel(), detect=lambda: found["gpus"])
    seen = []
    monkeypatch.setattr(core.engine, "start", lambda *a, **k: seen.append(core.engine.gpu_visible) or "http://x")
    core.start_engine()
    assert seen == ["GPU-aaa,GPU-bbb"] and core.gpus() == found["gpus"]
    s = core.get_settings()
    assert app.role(s, "thorough")[1] == "qwen3.8:27b-q8_0" and app.role(s, "quick")[1] == "qwen3:8b"
    assert s.roles_set is True
    saved = json.loads((app.data_dir() / "config.json").read_text())
    assert saved["roles_set"] is True and saved["thorough_model"] == "qwen3.8:27b-q8_0"
    assert saved["gpus"] == ["GPU-aaa", "GPU-bbb"]
    assert len(core.notices) == 1
    found["gpus"] = _fake_gpus("aaa", "bbb", "ccc")
    core.start_engine()
    assert seen[-1] == "GPU-aaa,GPU-bbb,GPU-ccc" and len(core.notices) == 2
    assert core.notices[-1].startswith("New GPU found: Card ccc.")


def test_core_default_roles_cpu_only_and_no_nvidia(tmp_home, monkeypatch):
    core = Core(model=ScriptedModel(), detect=lambda: [])
    monkeypatch.setattr(core.engine, "start", lambda *a, **k: "http://x")
    core.start_engine()
    s = core.get_settings()
    assert s.thorough_model == s.quick_model == "qwen3:8b" and s.roles_set and core.engine.gpu_visible is None


def test_set_settings_restarts_on_gpu_change(tmp_home, monkeypatch):
    core = Core(model=ScriptedModel(), detect=lambda: _fake_gpus("aaa", "bbb"))
    calls = []
    monkeypatch.setattr(core.engine, "start", lambda *a, **k: "http://x")
    core.start_engine()  # caches the detection
    monkeypatch.setattr(core.engine, "running", lambda: True)
    monkeypatch.setattr(core.engine, "stop", lambda: calls.append("stop"))
    monkeypatch.setattr(core.engine, "start", lambda *a, **k: calls.append(("start", core.engine.gpu_visible)) or "http://x")
    s = core.get_settings()
    s.theme = "Dark"
    core.set_settings(s)
    assert calls == []
    s.gpus = ["GPU-bbb"]
    core.set_settings(s)
    assert calls == ["stop", ("start", "GPU-bbb")]
    calls.clear()
    s.cpu_only = True
    core.set_settings(s)
    assert calls == ["stop", ("start", "-1")]
    calls.clear()
    s.cpu_only, s.kv_cache = False, "q8_0"
    core.set_settings(s)
    assert calls == ["stop", ("start", "GPU-bbb")]


# ---- Task 5: role-aware core ----
import requests  # noqa: E402


def _cfg(url, payload):
    requests.post(url + "/_config", json=payload, timeout=5).raise_for_status()


def _fake_get(url, path):
    return requests.get(url + path, timeout=5).json()


def _role_core(home, url, thorough, quick, **kw):
    core = Core(home=home, **kw)
    s = core.get_settings()
    s.provider, s.ollama_url, s.roles_set = "ollama", url, True
    s.thorough_model, s.quick_model = thorough, quick
    core.set_settings(s)
    return core


def test_ask_routes_by_mode(sample_home):
    m1, m2 = ScriptedModel(answer=CITES_P1_P2), ScriptedModel(answer=CITES_P1_P2)
    core = Core(home=sample_home, models_by_role={"thorough": m1, "quick": m2})
    ev = list(core.ask("anything", core.new_session(), mode="quick"))[-1]
    assert ev.kind == "answer" and ev.header.startswith("Quick · ") and m2.calls and not m1.calls
    ev = list(core.ask("why does P0301 happen", core.new_session()))[-1]
    assert ev.header.startswith("Thorough · ") and m1.calls
    assert ev.header == "Thorough · qwen3:8b · thinking off"  # injected: capabilities unknown -> off


def test_injected_model_serves_both_roles(sample_home):
    m = ScriptedModel(answer=CITES_P1_P2)
    core = Core(home=sample_home, model=m)
    for mode in ("quick", "thorough"):
        assert list(core.ask("x", core.new_session(), mode=mode))[-1].kind == "answer"


def test_ask_fallback_header(sample_home, fake_ollama_url, monkeypatch):
    _cfg(fake_ollama_url, {"models": {"a:1": {}, "b:1": {}}})
    core = _role_core(sample_home, fake_ollama_url, "a:1", "b:1")
    monkeypatch.setattr(app.RoleSlots, "ensure", lambda self, *a, **k: app.Ensure("big", None, True))
    monkeypatch.setattr(app, "build_model", lambda *a, **k: ScriptedModel(answer=CITES_P1_P2))
    ev = list(core.ask("x", core.new_session(), mode="quick"))[-1]
    assert ev.kind == "answer"
    assert ev.header == "Quick model isn't loaded; answered with Thorough (big)."


def test_ask_local_header_and_think_from_capabilities(sample_home, fake_ollama_url):
    _cfg(fake_ollama_url, {"models": {"a:1": {"capabilities": ["completion", "tools", "thinking"]},
                                      "b:1": {"capabilities": ["completion", "tools"]}}})
    core = _role_core(sample_home, fake_ollama_url, "a:1", "b:1")
    ev = list(core.ask("why?", core.new_session()))[-1]
    assert ev.kind == "answer" and ev.header == "Thorough · a:1 · thinking on"
    ev = list(core.ask("x", core.new_session(), mode="quick"))[-1]
    assert ev.header == "Quick · b:1 · thinking off"
    assert ["a:1", -1] in _fake_get(fake_ollama_url, "/_generates")["generates"]


def test_ask_cloud_role_without_key(sample_home, monkeypatch):
    monkeypatch.setattr(app.keyring, "get_password", lambda *a: None)
    core = Core(home=sample_home, model=ScriptedModel(answer=CITES_P1_P2))
    s = core.get_settings()
    s.thorough_provider, s.thorough_model = "anthropic", "claude-x"
    core.set_settings(s)
    sess = core.new_session()
    evs = list(core.ask("why?", sess))
    assert len(evs) == 1 and evs[0].kind == "error" and "Anthropic (Claude) API key" in evs[0].text
    ev = list(core.ask("torque spec", sess))[-1]
    assert ev.kind == "answer" and ev.header.startswith("Quick · ")


def test_ask_cloud_header(sample_home, monkeypatch):
    monkeypatch.setattr(app.keyring, "get_password", lambda *a: "k")
    core = Core(home=sample_home, model=ScriptedModel(answer=CITES_P1_P2))
    s = core.get_settings()
    s.thorough_provider, s.thorough_model = "anthropic", "claude-x"
    core.set_settings(s)
    assert list(core.ask("why?", core.new_session()))[-1].header == "Thorough · Anthropic (Claude) · claude-x"


def test_ask_load_error_is_one_line_error(sample_home, fake_ollama_url, monkeypatch):
    _cfg(fake_ollama_url, {"models": {"a:1": {}, "b:1": {}}})
    core = _role_core(sample_home, fake_ollama_url, "a:1", "b:1")

    def boom(self, *a, **k):
        raise requests.ConnectionError("refused\nsecond line")
    monkeypatch.setattr(app.RoleSlots, "ensure", boom)
    evs = list(core.ask("x", core.new_session()))
    assert len(evs) == 1 and evs[0].kind == "error" and "\n" not in evs[0].text
    assert evs[0].text.startswith("Couldn't load the Thorough model")


def test_missing_role_models(tmp_home, fake_ollama_url):
    _cfg(fake_ollama_url, {"models": {"a:1": {}, "qwen3:latest": {}}})
    core = Core()
    _ext(core, fake_ollama_url, "a:1", "b:1")
    assert core.missing_role_models() == ["b:1"]
    assert core.status() == Status(False, "Not installed: b:1. Click Pull role models.")
    _ext(core, fake_ollama_url, "qwen3", "qwen3")  # implicit :latest
    assert core.missing_role_models() == []
    _ext(core, fake_ollama_url, "x:1", "x:1")
    assert core.missing_role_models() == ["x:1"]
    _ext(core, "http://127.0.0.1:9", "x:1", "x:1")
    assert core.missing_role_models() == []  # unreachable: unknown, not missing


def test_status_ok_lists_roles(tmp_home, fake_ollama_url):
    _cfg(fake_ollama_url, {"models": {"a:1": {}, "b:1": {}}})
    core = Core()
    _ext(core, fake_ollama_url, "a:1", "b:1")
    st = core.status()
    assert st.ok and "Thorough a:1" in st.text and "Quick b:1" in st.text


def test_status_loading_text(tmp_home, fake_ollama_url):
    _cfg(fake_ollama_url, {"models": {"a:1": {}}})
    core = Core()
    _ext(core, fake_ollama_url, "a:1", "a:1")
    core.loading_text = "Loading Thorough (a:1)…"
    assert core.status() == Status(False, "Loading Thorough (a:1)…")


def test_preload_roles_records_times_and_notices(tmp_home, fake_ollama_url, monkeypatch):
    _cfg(fake_ollama_url, {"vram": 5000, "models": {"a:1": {"size": 2000, "load_ns": 3_000_000_000},
                                                    "b:1": {"size": 1000, "load_ns": 2_000_000_000}}})
    core = Core()
    _ext(core, fake_ollama_url, "a:1", "b:1")
    rep = core.preload_roles()
    assert rep is not None and rep.both_fit and core.both_fit
    assert core.load_times == {"thorough": 3.0, "quick": 2.0} and core.notices == [] and core.loading_text is None
    # a budget that can't hold both, GPU engine, swapping off -> the swapping notice
    for n in ("a:1", "b:1"):
        requests.post(fake_ollama_url + "/api/generate", json={"model": n, "keep_alive": 0}, timeout=5)
    _cfg(fake_ollama_url, {"vram": 2500})
    core2 = Core()
    s = core2.get_settings()
    s.provider, s.thorough_model, s.quick_model, s.swapping = "engine", "a:1", "b:1", False
    core2.set_settings(s)
    monkeypatch.setattr(core2.engine, "running", lambda: True)
    core2.engine.url, core2.engine.gpu_visible = fake_ollama_url, "GPU-x"
    core2.preload_roles()
    assert not core2.both_fit and app.NOTICE_NO_FIT in core2.notices


def test_preload_roles_unreachable_is_noop(tmp_home):
    core = Core()
    _ext(core, "http://127.0.0.1:9", "a:1", "b:1")
    assert core.preload_roles() is None and core.notices == [] and core.loading_text is None
    core.settings.provider = "engine"  # engine not running
    assert core.preload_roles() is None


def test_preload_roles_model_error_becomes_notice(tmp_home, fake_ollama_url):
    core = Core()
    _ext(core, fake_ollama_url, "nope:1", "nope:1")  # not installed: the fake's generate answers 404
    assert core.preload_roles() is None
    assert len(core.notices) == 1 and core.notices[0].startswith("Couldn't load the role models")


def test_shutdown_unloads_on_external_ollama(tmp_home, fake_ollama_url):
    _cfg(fake_ollama_url, {"models": {"a:1": {}, "b:1": {}, "other:1": {}}})
    core = Core()
    _ext(core, fake_ollama_url, "a:1", "b:1")
    core.preload_roles()
    requests.post(fake_ollama_url + "/api/generate", json={"model": "other:1", "keep_alive": -1}, timeout=5)
    core.shutdown()
    gens = _fake_get(fake_ollama_url, "/_generates")["generates"]
    assert [g for g in gens if g[1] == 0] == [["a:1", 0], ["b:1", 0]]


def test_shutdown_engine_provider_makes_no_unload_calls(tmp_home, fake_ollama_url, monkeypatch):
    _cfg(fake_ollama_url, {"models": {"a:1": {}}})
    core = Core()
    s = core.get_settings()
    s.thorough_model = s.quick_model = "a:1"
    core.set_settings(s)
    stopped = []
    monkeypatch.setattr(core.engine, "stop", lambda: stopped.append(1))
    monkeypatch.setattr(core, "_unload_roles", lambda base: pytest.fail("no unload on the built-in engine"))
    core.shutdown()
    assert stopped == [1] and _fake_get(fake_ollama_url, "/_generates")["generates"] == []


def test_core_starts_from_v1_config(tmp_home):
    tmp_home.mkdir(parents=True, exist_ok=True)
    (tmp_home / "config.json").write_text(json.dumps(
        {"provider": "cloud", "cloud_model": "anthropic/claude-x", "theme": "Ocean"}))
    core = Core(home=tmp_home)
    assert core.status().text and app.role(core.get_settings(), "thorough")[0] == "anthropic"


# ---- Task 5 fix round 1: :latest canonicalisation, preload/ask serialisation, both_fit reset ----
def test_bare_role_name_matches_latest_through_preload_and_shutdown(tmp_home, fake_ollama_url):
    _cfg(fake_ollama_url, {"models": {"qwen3:latest": {}, "b:1": {}}})
    core = Core()
    _ext(core, fake_ollama_url, "qwen3", "b:1")
    assert core.missing_role_models() == []
    rep = core.preload_roles()
    assert rep is not None and rep.both_fit is True and core.both_fit is True
    assert core.load_times.keys() == {"thorough", "quick"}
    gens = _fake_get(fake_ollama_url, "/_generates")["generates"]
    assert gens == [["qwen3:latest", -1], ["b:1", -1]]  # loaded once each, no unload/swap
    core.shutdown()
    gens = _fake_get(fake_ollama_url, "/_generates")["generates"]
    assert ["qwen3:latest", 0] in gens and ["b:1", 0] in gens


def test_ask_waits_for_inflight_preload_and_keeps_loading_text(sample_home, fake_ollama_url, monkeypatch):
    _cfg(fake_ollama_url, {"models": {"a:1": {}, "b:1": {}}})
    core = _role_core(sample_home, fake_ollama_url, "a:1", "b:1")
    monkeypatch.setattr(app, "build_model", lambda *a, **k: ScriptedModel(answer=CITES_P1_P2))
    order, started, gate, ensured = [], threading.Event(), threading.Event(), threading.Event()
    real_preload = app.RoleSlots.preload

    def slow_preload(self, *a, **k):
        started.set()
        assert gate.wait(10)
        order.append("preload-end")
        return real_preload(self, *a, **k)

    def spy_ensure(self, want, other, swapping, both_fit):
        order.append("ensure")
        ensured.set()
        return app.Ensure(want, None, False)
    monkeypatch.setattr(app.RoleSlots, "preload", slow_preload)
    monkeypatch.setattr(app.RoleSlots, "ensure", spy_ensure)
    t1 = threading.Thread(target=core.preload_roles)
    t1.start()
    assert started.wait(10)
    events = []
    t2 = threading.Thread(target=lambda: events.extend(core.ask("x", core.new_session())))
    t2.start()
    assert not ensured.wait(0.5)  # ask is blocked behind the preload
    assert core.loading_text == "Loading Thorough (a:1)…"  # and did not clear the preload's text
    gate.set()
    t1.join(10)
    t2.join(10)
    assert order == ["preload-end", "ensure"] and events[-1].kind == "answer"
    assert core.loading_text is None and core.both_fit is True


def test_both_fit_reset_by_settings_and_next_ask_swaps(sample_home, fake_ollama_url, monkeypatch):
    _cfg(fake_ollama_url, {"models": {"a:1": {}, "b:1": {}, "c:1": {}}})
    core = _role_core(sample_home, fake_ollama_url, "a:1", "b:1")
    monkeypatch.setattr(app, "build_model", lambda *a, **k: ScriptedModel(answer=CITES_P1_P2))
    assert core.both_fit is None
    core.preload_roles()
    assert core.both_fit is True
    s = core.get_settings()
    s.theme = "Dark"
    core.set_settings(s)
    assert core.both_fit is True  # unrelated setting: kept
    s.quick_model = "c:1"
    core.set_settings(s)
    assert core.both_fit is None
    before = len(_fake_get(fake_ollama_url, "/_generates")["generates"])
    ev = list(core.ask("x", core.new_session(), mode="quick"))[-1]
    assert ev.kind == "answer"
    gens = _fake_get(fake_ollama_url, "/_generates")["generates"][before:]
    assert gens == [["a:1", 0], ["c:1", -1]]  # evicts the other resident model first (swapping on)


def test_both_fit_none_when_preload_skipped_or_fails(tmp_home, fake_ollama_url):
    core = Core()
    _ext(core, "http://127.0.0.1:9", "a:1", "b:1")
    core.both_fit = True
    assert core.preload_roles() is None and core.both_fit is None
    _ext(core, fake_ollama_url, "nope:1", "nope:1")
    core.both_fit = True
    core.preload_roles()
    assert core.both_fit is None
