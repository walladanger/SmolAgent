import json
import threading

import pytest

import app
from app import Core, Event, EngineError, NO_TOOLS_WARNING, Status, render_page
from conftest import FAKE_OLLAMA, RaisingModel, ScriptedModel  # noqa: F401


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


def test_status_external_ok_no_model_and_no_tools(tmp_home, fake_ollama_url):
    core = Core(model=ScriptedModel())
    s = core.get_settings()
    s.provider, s.ollama_url, s.ollama_model = "ollama", fake_ollama_url, "missing:1b"
    core.set_settings(s)
    assert core.status() == Status(False, "No model installed yet. Click Pull recommended model.")
    for name in ("good:1b", "notools:1b"):
        list(core.models().pull(name))
    notools, good = "notools:1b", "good:1b"
    s.ollama_model = notools
    core.set_settings(s)
    assert core.status() == Status(False, NO_TOOLS_WARNING)
    s.ollama_model = good
    core.set_settings(s)
    assert core.status() == Status(True, f"Ollama · {good} · {fake_ollama_url}")


def test_status_cloud(tmp_home, monkeypatch):
    monkeypatch.setattr(app.keyring, "get_password", lambda *a: None)
    core = Core(model=ScriptedModel())
    s = core.get_settings()
    s.provider, s.cloud_model = "cloud", "gpt-x"
    core.set_settings(s)
    assert core.status() == Status(False, "Add your API key in Settings.")
    monkeypatch.setattr(app.keyring, "get_password", lambda *a: "k")
    assert core.status() == Status(True, "Cloud · gpt-x")
    with pytest.raises(EngineError):
        core.models()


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
    assert core._get_model() is m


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
    built = []
    state = {"on": True}
    monkeypatch.setattr(core.engine, "installed_version", lambda: "v1")
    monkeypatch.setattr(core.engine, "running", lambda: state["on"])
    monkeypatch.setattr(core, "status", lambda: Status(True, "ok") if state["on"] else Status(False, ENGINE_DOWN))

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
    assert sess.agent is agent and agent.model is core._model and len(agent.memory.steps) > steps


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
