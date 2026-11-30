"""Entry-point, selftest and background-startup tests. The v0.2 Gradio UI was removed in Stage 14;
these are the non-Gradio tests that remained."""
import sys
import time
import types

import pytest

import app
from app import IndexJob, main, parse_args


# ---- selftest ----
def test_selftest_returns_zero_and_logs(tmp_home):
    assert main(["--selftest"]) == 0
    assert "selftest OK" in (tmp_home / "logs" / "selftest.log").read_text()


def test_selftest_restores_env_and_uses_temp_home(tmp_home, monkeypatch):
    import os
    before = os.environ["SMOLAGENT_HOME"]
    assert main(["--selftest"]) == 0
    assert os.environ["SMOLAGENT_HOME"] == before
    assert not (tmp_home / "index.db").exists()  # work happened in a temp dir, not the real one


def test_selftest_survives_no_stdout(tmp_home, monkeypatch):
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    assert main(["--selftest"]) == 0
    assert (tmp_home / "logs" / "app.log").exists()


def test_gui_selftest_skipped_off_windows(tmp_home, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert main(["--gui-selftest"]) == 0
    assert "skipped (not Windows)" in (tmp_home / "logs" / "selftest.log").read_text()


def test_gui_selftest_reports_import_failure(tmp_home, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(app, "_gui_selftest_body", lambda: (_ for _ in ()).throw(ImportError("no clr")))
    assert main(["--gui-selftest"]) == 1
    assert "gui-selftest FAILED" in (tmp_home / "logs" / "selftest.log").read_text()


def test_selftest_reports_failure(tmp_home, monkeypatch):
    monkeypatch.setattr(app.Library, "search", lambda self, q, k=8: [])
    assert main(["--selftest"]) == 1
    assert "selftest FAILED" in (tmp_home / "logs" / "selftest.log").read_text()


def test_parse_args():
    a = parse_args(["--engine-selftest", "--model", "tiny:1b"])
    assert a.engine_selftest and a.model == "tiny:1b" and not a.selftest and not a.no_window
    assert parse_args([]).model == app.ENGINE_SELFTEST_MODEL
    assert parse_args(["--no-window"]).no_window
    # the v0.2 Gradio flag is gone (Stage 14)
    with pytest.raises(SystemExit):
        parse_args(["--ui", "gradio"])


def test_selftest_logs_agent_roundtrip_step(tmp_home):
    assert main(["--selftest"]) == 0
    assert "selftest step agent-roundtrip OK" in (tmp_home / "logs" / "selftest.log").read_text()


def test_agent_roundtrip_restores_env(lib_with_sample, monkeypatch):
    import os
    monkeypatch.setenv("OLLAMA_API_BASE", "http://before:1")
    app._agent_roundtrip(lib_with_sample)
    assert os.environ["OLLAMA_API_BASE"] == "http://before:1"
    monkeypatch.delenv("OLLAMA_API_BASE")
    app._agent_roundtrip(lib_with_sample)
    assert "OLLAMA_API_BASE" not in os.environ


def test_selftest_fails_loudly_when_litellm_is_missing(tmp_home, monkeypatch):
    def boom(*a, **k):
        raise ImportError("Please install 'litellm' extra to use LiteLLMModel")
    monkeypatch.setattr(app, "build_model", boom)
    assert main(["--selftest"]) == 1
    assert "litellm" in (tmp_home / "logs" / "selftest.log").read_text()


def test_selftest_fails_loudly_when_agent_prompts_are_missing(tmp_home, monkeypatch):
    def no_prompts(*a, **k):  # what the frozen exe hit on Windows CI
        raise ModuleNotFoundError("No module named 'smolagents.prompts'")
    monkeypatch.setattr(app, "build_agent", no_prompts)
    assert main(["--selftest"]) == 1
    assert "smolagents.prompts" in (tmp_home / "logs" / "selftest.log").read_text()


def test_agent_roundtrip_fails_when_no_tool_runs(lib_with_sample, monkeypatch):
    class NoSearch(app.SearchManualsTool):
        def forward(self, query, k=None):
            return 'No matches for "x".'
    monkeypatch.setattr(app, "SearchManualsTool", NoSearch)
    with pytest.raises(AssertionError, match="search_manuals"):
        app._agent_roundtrip(lib_with_sample)


def test_selftest_closes_index_before_temp_cleanup(tmp_home, strict_tempdir):
    assert main(["--selftest"]) == 0
    assert "selftest OK" in (tmp_home / "logs" / "selftest.log").read_text()


def test_core_shutdown_closes_library(tmp_home):
    from conftest import HAS_PROC_FD, open_files_under
    core = app.Core(home=tmp_home)
    core.library.stats()
    core.shutdown()
    if HAS_PROC_FD:
        assert open_files_under(tmp_home) == []
    with pytest.raises(Exception):
        core.library.stats()


# ---- engine selftest ----
def test_check_engine_selftest_classifies_events():
    pc = {"sample.pdf": 2}
    step = app.Event("step", 'searched "caliper"')
    good = app.Event("answer", "Remove the caliper bolts (sample.pdf, p.1).")
    assert app.check_engine_selftest([step, good], pc) == ([], [])
    fails, warns = app.check_engine_selftest([step, app.Event("answer", "Undo two bolts.")], pc)
    assert fails == [] and warns == ["the answer doesn't mention the caliper", "the answer cites no manual page"]
    fails, _ = app.check_engine_selftest([good], pc)
    assert fails == ["no tool was executed (no step events)"]
    fails, _ = app.check_engine_selftest([step, app.Event("error", "Couldn't get an answer")], pc)
    assert fails == ["the run didn't end in an answer: Couldn't get an answer"]
    fails, _ = app.check_engine_selftest([], pc)
    assert fails == ["no tool was executed (no step events)", "the run didn't end in an answer: no events"]


@pytest.fixture
def fake_engine_selftest(tmp_home, release_server, monkeypatch):
    """--engine-selftest wiring with fakes: the engine installs for real from the fake release server,
    runs as fake_ollama, and the agent's model is scripted (its answer never says 'caliper')."""
    from conftest import CITES_P1_P2, FAKE_OLLAMA, ScriptedModel
    monkeypatch.setattr(app, "ENGINE_PINNED", "v9.9.9")
    monkeypatch.setattr(app, "has_amd_gpu", lambda: False)
    monkeypatch.setattr(app.Engine, "command", lambda self: [sys.executable, str(FAKE_OLLAMA), "{port}"])
    real_core, made = app.Core, []

    def make_core(home=None, model=None, engine=None):
        c = real_core(home=home, model=ScriptedModel(answer=CITES_P1_P2))
        c.engine.base_url = release_server.url
        made.append(c)
        return c

    monkeypatch.setattr(app, "Core", make_core)
    return types.SimpleNamespace(made=made, core_cls=real_core)


def test_engine_selftest_end_to_end_with_fakes(tmp_home, fake_engine_selftest, strict_tempdir):
    assert main(["--engine-selftest", "--model", "tiny:1b"]) == 0
    log = (tmp_home / "logs" / "selftest.log").read_text()
    assert "engine-selftest OK" in log
    assert "engine-selftest WARNING: the answer doesn't mention the caliper" in log
    assert (tmp_home / "logs" / "engine.log").exists()  # copied out of the temp home (M10)
    assert not fake_engine_selftest.made[0].engine.running()


def test_engine_selftest_fails_when_no_tool_runs(tmp_home, fake_engine_selftest, monkeypatch):
    monkeypatch.setattr(fake_engine_selftest.core_cls, "_step_text", staticmethod(lambda call: None))  # no steps
    assert main(["--engine-selftest", "--model", "tiny:1b"]) == 1
    assert "no tool was executed" in (tmp_home / "logs" / "selftest.log").read_text()


def test_engine_selftest_sets_both_roles(tmp_home, monkeypatch):
    seen = []

    class FakeCore:
        def __init__(self, *a, **k):
            self.settings = app.Settings()
            self.engine = types.SimpleNamespace(running=lambda: False)
            self.library = types.SimpleNamespace(page_counts=lambda: {"sample.pdf": 2})

        def install_engine(self): pass
        def start_engine(self): pass
        def models(self): return types.SimpleNamespace(pull=lambda m: iter([types.SimpleNamespace(status="success")]))
        def get_settings(self): return app.Settings()
        def set_settings(self, s): seen.append(s)
        def index_folder(self, f): pass
        def new_session(self): return None
        def ask(self, q, sess, mode="auto"):
            seen.append(mode)
            yield app.Event("step", 'searched "x"')
            yield app.Event("answer", "Remove the caliper (sample.pdf, p.1).")
        def shutdown(self): pass

    monkeypatch.setattr(app, "Core", FakeCore)
    assert main(["--engine-selftest", "--model", "tiny:1b"]) == 0
    s = next(x for x in seen if isinstance(x, app.Settings))
    assert s.thorough_model == s.quick_model == "tiny:1b" and s.roles_set is True and "thorough" in seen


# ---- role-aware startup ----
def _wait_for(pred, secs=10):
    end = time.time() + secs
    while not pred() and time.time() < end:
        time.sleep(0.02)
    return pred()


def test_background_startup_preloads_on_ollama(tmp_home, fake_ollama_url):
    import requests
    requests.post(fake_ollama_url + "/_config", json={"models": {"a:1": {}, "b:1": {}}}, timeout=5)
    core = app.Core(home=tmp_home)
    s = core.get_settings()
    s.provider, s.ollama_url, s.thorough_model, s.quick_model = "ollama", fake_ollama_url, "a:1", "b:1"
    core.set_settings(s)
    app._background_startup(core, IndexJob(core))
    assert _wait_for(lambda: set(core.load_times) == {"thorough", "quick"})


def test_background_startup_skips_preload_when_role_model_missing(tmp_home, fake_ollama_url):
    import requests
    requests.post(fake_ollama_url + "/_config", json={"models": {"a:1": {}}}, timeout=5)
    core = app.Core(home=tmp_home)
    s = core.get_settings()
    s.provider, s.ollama_url, s.thorough_model, s.quick_model = "ollama", fake_ollama_url, "a:1", "b:1"
    core.set_settings(s)
    app._background_startup(core, IndexJob(core))
    time.sleep(0.5)
    assert requests.get(fake_ollama_url + "/_generates", timeout=5).json()["generates"] == []


def test_background_startup_reindexes_non_empty_library(sample_home, monkeypatch):
    from conftest import ScriptedModel
    folder = sample_home.parent / "pdfs"  # where sample_home was indexed from
    core = app.Core(home=sample_home, model=ScriptedModel())
    s = core.get_settings()
    s.provider, s.pdf_folder = "cloud", str(folder)
    core.set_settings(s)
    assert core.library.page_counts()
    job = IndexJob(core)
    app._background_startup(core, job)
    assert _wait_for(lambda: not job.active() and "Done." in job.text, secs=30)
    assert job.log  # incremental re-index ran and summarised
